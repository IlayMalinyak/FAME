from __future__ import annotations
import os
import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Subset
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
from astropy.io import fits
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import matplotlib as mpl
import yaml
import json
from collections import OrderedDict
import datetime
import sys
from os import path

ROOT_DIR = path.dirname(path.dirname(path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from transforms.transforms import *
from dataset.dataset import SpectraDataset
from nn.models import *
from nn.spectra_models import *
from nn.train import *
from nn.utils import init_model, load_checkpoints_ddp, load_scheduler
from nn.optim import QuantileLoss, CQR
from util.utils import *
from util.scalars import *
from postprocess.unimodal import postprocess_spectra, plot_reconstruction

MODELS = {'CNNEncoder': CNNEncoder, 'MultiEncoder': MultiEncoder,
            'MultiTaskRegressor': MultiTaskRegressor, 'SpectralViT': SpectralViT,
            'SpectralViT2': SpectralViT2,
            'DualAxisTransformer': DualAxisTransformer,
            'SpectralUNetAxial': SpectralUNetAxial,
           'CNNEncoderDecoder': CNNEncoderDecoder,}

def get_dfs(filter_df=True, n_samples=None):
    cat_path = '/home/ilay.kamai/work/gaia/dataset_catalog.pkl'
    if not os.path.exists(cat_path):
        cat_path = '/home/ilay.kamai/work/gaia/dataset_catalog.csv'
    
    print(f"Loading GAIA catalog from {cat_path}...")
    if cat_path.endswith('.pkl'):
        gaia_catalog = pd.read_pickle(cat_path)
    else:
        gaia_catalog = pd.read_csv(cat_path)
    
    # Map GSP-Phot names to standardized names if necessary
    mapping = {
        'teff_gspphot': 'teff',
        'logg_gspphot': 'logg',
        'mh_gspphot': 'feh',
        'parallax': 'parallax',
        'pmra': 'pmra',
        'pmdec': 'pmdec',
        'ruwe': 'ruwe'
    }
    
    for old_col, new_col in mapping.items():
        if old_col in gaia_catalog.columns and new_col not in gaia_catalog.columns:
            gaia_catalog = gaia_catalog.rename(columns={old_col: new_col})
            
    # Merge with Multimodal catalog to get higher-fidelity labels (LAMOST/APOGEE fallbacks)
    multi_path = '/home/ilay.kamai/work/multimodal/multimodal_df_min1.parquet'
    if os.path.exists(multi_path):
        print(f"Merging with multimodal catalog from {multi_path} to improve label coverage...")
        # Load only necessary columns from multimodal catalog
        multi_df = pd.read_parquet(multi_path, columns=['gaia_source_id', 'teff', 'logg', 'feh'])
        
        # DEDUPLICATION: Ensure one label set per GAIA source to prevent catalog inflation
        before_multi_len = len(multi_df)
        multi_df = multi_df.drop_duplicates(subset=['gaia_source_id'])
        if len(multi_df) < before_multi_len:
            print(f"  Removed {before_multi_len - len(multi_df)} duplicate entries from multimodal catalog.")

        multi_df = multi_df.rename(columns={
            'teff': 'multi_teff',
            'logg': 'multi_logg',
            'feh': 'multi_feh'
        })
        
        # Merge on GAIA ID
        gaia_catalog = gaia_catalog.merge(multi_df, left_on='source_id', right_on='gaia_source_id', how='left')
        
        # Use multimodal labels as fallbacks or primary sources
        for c in ['teff', 'logg', 'feh']:
            # Fill NaNs in original catalog with multimodal values
            gaia_catalog[c] = gaia_catalog[c].fillna(gaia_catalog[f'multi_{c}'])
            # Cleanup temporary columns
            gaia_catalog = gaia_catalog.drop(columns=[f'multi_{c}'])
        
        if 'gaia_source_id' in gaia_catalog.columns:
            gaia_catalog = gaia_catalog.drop(columns=['gaia_source_id'])
            
    key_params = ['teff', 'logg', 'feh']
    
    # We no longer drop rows with NaNs to allow for SSL pre-training on the 5.7M samples
    available_keys = [k for k in key_params if k in gaia_catalog.columns]
    print(f"Total entries in GAIA catalog (including multiple observations): {len(gaia_catalog)}")
    labeled_count = gaia_catalog[available_keys].dropna().shape[0]
    print(f"Supervised samples (non-NaN labels): {labeled_count} ({labeled_count/len(gaia_catalog):.1%})")
    
    # Normalize parameters using standard BOUNDS
    print("Parameter value ranges after normalization:")
    for c in available_keys:
        # Standardize target bounds to permit cross-dataset inference (e.g. LAMOST / APOGEE)
        min_b = BOUNDS[f'MIN_{c.upper()}']
        max_b = BOUNDS[f'MAX_{c.upper()}']
        
        gaia_catalog.loc[:, c] = (gaia_catalog[c] - min_b) / (max_b - min_b)
        print(f"{c}: {gaia_catalog[c].min():.3f} to {gaia_catalog[c].max():.3f}, NaNs: {gaia_catalog[c].isna().sum()}")

    # # Inject default SNR to satisfy PyTorch Weighting checks in train.py before DDP loads dynamic SNR
    # gaia_catalog['snr'] = 1.0



    if n_samples is not None:
        if n_samples < 1:
            n_samples = int(n_samples * len(gaia_catalog))
        gaia_catalog = gaia_catalog.sample(n_samples)
    
    # Split the data
    train_df, val_df = train_test_split(gaia_catalog, test_size=0.2, random_state=1234)
    test_df, val_df = train_test_split(val_df, test_size=0.5, random_state=1234)

    return train_df, val_df, test_df

def get_dataset(df, transforms, args):
    return SpectraDataset(args.data_dir,
                            transforms=transforms, df=df,
                            max_len=args.max_len,
                            target_norm=args.target_norm,
                            id='source_id',
                            labels=args.prediction_labels)

def get_model(args, args_dir):
    model_args = Container(**yaml.safe_load(open(args_dir, 'r'))[f'{args.model_name}'])
    if args.use_meta:
        assert model_args.meta_dim == len(args.meta_labels), 'inconsistent meta dims'
    conformer_args = Container(**yaml.safe_load(open(args_dir, 'r'))['Conformer'])
    model = MODELS[args.model_name](model_args, transformer_args=conformer_args)
    model = init_model(model, model_args)
    model_args_dict = {'model_args': model_args.__dict__,
                 'conformer_args': conformer_args.__dict__}
    return model, model_args_dict

def test_dataset_samples(dataset, num_iters=100):
    print("Testing data loader logic and plotting samples...")
    save_dir = '/home/ilay.kamai/work/MultiDESA/images'
    os.makedirs(save_dir, exist_ok=True)
    
    for i in range(num_iters):
        data = dataset[i]
        if data is None: continue
        if len(data) == 2:
            data, indices = data
        spec_masked, spec, y, mask, _, info = data
        print(f"Sample {i} shapes: spec_masked: {spec_masked.shape}, spec: {spec.shape}")
        
        # Plotting the spectrum
        plt.figure(figsize=(10, 4))
        # Ensure we are working with numpy arrays for plotting
        if torch.is_tensor(spec):
            spec_np = spec.detach().cpu().numpy()
        else:
            spec_np = spec
            
        if 'wavelength' in info:
            wv = info['wavelength']
            if torch.is_tensor(wv):
                wv = wv.detach().cpu().numpy()
            if len(wv) == len(spec_np):
                plt.plot(wv, spec_np, label='Flux')
                plt.xlabel('Wavelength')
            else:
                plt.plot(spec_np, label='Flux')
                plt.xlabel('Index')
        else:
            plt.plot(spec_np, label='Flux')
            plt.xlabel('Index')
            
        plt.ylabel('Flux')
        # Use source_id for title if available
        source_id = info.get('source_id', i)
        plt.title(f"GAIA Spectrum Sample (Source ID: {source_id})")
        plt.legend()
        plt.tight_layout()
        save_path = os.path.join(save_dir, f'gaia_sample_{i}.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved plot to {save_path}")

if __name__ == "__main__":
    local_rank, world_size, gpus_per_node = setup()
    args_dir = '/home/ilay.kamai/work/MultiDESA/configs/gaia.yaml'
    data_args = Container(**yaml.safe_load(open(args_dir, 'r'))['Data'])
    # If loading checkpoint, use its directory as log_dir
    if data_args.load_checkpoint and hasattr(data_args, 'checkpoint_path') and data_args.checkpoint_path:
        checkpoint_dir = os.path.dirname(data_args.checkpoint_path)
        print(f"Loading checkpoint from {data_args.checkpoint_path}")
        print(f"Using checkpoint directory as log_dir: {checkpoint_dir}")
        data_args.log_dir = checkpoint_dir
    else:
        current_date = datetime.date.today().strftime("%Y-%m-%d-%H-%M")
        os.makedirs(f"{data_args.log_dir}", exist_ok=True)
        os.makedirs(f"{data_args.log_dir}/{current_date}", exist_ok=True)
        data_args.log_dir = f"{data_args.log_dir}/{current_date}"
    
    train_df, val_df, test_df = get_dfs(filter_df=False)
    # GAIA BP-RP is already relatively clean; avoid wavelength slicing for now.
    # We use RobustScaler to individually center and normalize the raw flux (which is very small)
    # based on the IQR, without destroying relative shape features.
    gaia_transforms = Compose([RobustScaler(eps=1e-18), ToTensor()])

    train_dataset = get_dataset(train_df, gaia_transforms, data_args)
    val_dataset = get_dataset(val_df, gaia_transforms, data_args)
    test_dataset = get_dataset(test_df, gaia_transforms, data_args)

    if local_rank == 0:
        test_dataset_samples(train_dataset, num_iters=5)

    num_workers = infer_num_workers()

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=local_rank)
    train_dataloader = DataLoader(train_dataset,
                                batch_size=int(data_args.batch_size), 
                                num_workers=num_workers,
                                collate_fn=collate_with_idx,
                                sampler=train_sampler,
                                drop_last=True,
                                prefetch_factor=2 if num_workers > 0 else None)

    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=local_rank)
    val_dataloader = DataLoader(val_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_with_idx,
                                sampler=val_sampler, 
                                num_workers=num_workers,
                                drop_last=True,
                                prefetch_factor=2 if num_workers > 0 else None)

    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, num_replicas=world_size, rank=local_rank)
    test_dataloader = DataLoader(test_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_with_idx,
                                sampler=test_sampler, 
                                num_workers=num_workers,
                                drop_last=True,
                                prefetch_factor=2 if num_workers > 0 else None)

    print("datasets sizes: ", len(train_dataset), len(val_dataset), len(test_dataset))
    
    model, model_args_dict = get_model(data_args, args_dir)
    model = model.to(local_rank)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters gaia model: {num_params}")

    optim_args = Container(**yaml.safe_load(open(args_dir, 'r'))['Optimization'])
    loss_fn = CQR(quantiles=optim_args.quantiles, reduction='none')
    ssl_loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(optim_args.max_lr), weight_decay=float(optim_args.weight_decay))

    trainer = MaskedRegressorTrainer(model=model, optimizer=optimizer,
                            criterion=loss_fn, ssl_criterion=ssl_loss_fn,
                            output_dim=len(data_args.prediction_labels), scaler=None,
                        scheduler=None, train_dataloader=train_dataloader,
                        val_dataloader=val_dataloader, device=local_rank, num_quantiles=len(optim_args.quantiles),
                            log_path=data_args.log_dir, range_update=None,
                                    accumulation_step=1, max_iter=np.inf, w_name='snr',
                                    meta_names=data_args.meta_labels, use_meta=data_args.use_meta,
                             exp_name=f'{data_args.exp_name}_{data_args.model_name}',) 

    complete_config = {
    "data_args": data_args.__dict__,
    "model_args": model_args_dict,
    "num_params": num_params,
    "model_structure": str(model),
    "trainer": trainer.__dict__,
    "loss_fn": str(loss_fn),
    "optim_args": optim_args.__dict__,
    "optimizer": str(optimizer)
    }
    
    config_save_path = f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_complete_config.yaml"
    if local_rank == 0:
        with open(config_save_path, "w") as config_file:
            json.dump(complete_config, config_file, indent=2, default=str)
        print(f"Configuration (with model structure) saved at {config_save_path}.")

    if data_args.mode == 'train':
        fit_res = trainer.fit(num_epochs=data_args.num_epochs, device=local_rank,
                            early_stopping=40, best='loss', conf=True) 
        if local_rank == 0:
            output_filename = f'{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_results.json'
            with open(output_filename, "w") as f:
                json.dump(fit_res, f, indent=2)
            fig, axes = plot_fit(fit_res, legend='gaia', train_test_overlay=True)
            plt.savefig(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_fit.png")
            plt.clf()
    
    elif data_args.mode == 'postproccess':
        print(f"loading features and dataframe from {data_args.postprocess_dir}...")
        data_args.log_dir = data_args.postprocess_dir 
        features_test = np.load(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy")
        df = pd.read_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")

    else:
        trainer.max_iter = data_args.isotropy_max_iter

        print("len val/test/train dataloader: ", len(val_dataloader), len(test_dataloader), len(train_dataloader))
        result_val = distributed_predict(trainer, val_dataset, data_args.batch_size,
                                         local_rank, collate_fn=collate_with_idx,
                                         num_workers=num_workers)
        result_test = distributed_predict(trainer, test_dataset, data_args.batch_size,
                                          local_rank, collate_fn=collate_with_idx,
                                          num_workers=num_workers)

        if local_rank == 0:
            preds_val, targets_val, features_val, info_val, val_loss = result_val
            preds, targets, features_test, info, test_loss = result_test

            cqr_errs = loss_fn.calibrate(preds_val, targets_val)
            preds_cqr = loss_fn.predict(preds, cqr_errs)

            df = save_predictions_to_dataframe(preds_cqr, targets, info,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                id_name='source_id')
            df.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv", index=False)
            
            df_val = save_predictions_to_dataframe(preds_val, targets_val, info_val,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                id_name='source_id')
            df_val.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_val_preds.csv", index=False)

            np.save(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy", features_test)
            np.save(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_val_features.npy", features_val)
            
            print("\nComputing SVD on features...")
            svd_dir = f"{data_args.log_dir}/svd_features"
            os.makedirs(svd_dir, exist_ok=True)
            
            U_test, S_test, Vt_test = np.linalg.svd(features_test, full_matrices=False)
            np.save(f"{svd_dir}/U_test.npy", U_test)
            np.save(f"{svd_dir}/S_test.npy", S_test)
            np.save(f"{svd_dir}/Vt_test.npy", Vt_test)
            
            U_val, S_val, Vt_val = np.linalg.svd(features_val, full_matrices=False)
            np.save(f"{svd_dir}/U_val.npy", U_val)
            np.save(f"{svd_dir}/S_val.npy", S_val)
            np.save(f"{svd_dir}/Vt_val.npy", Vt_val)
            print("postprocessing...")
            postprocess_spectra(df, features_test, ['TEFF', 'snr'], color_col='snr', snr_col='snr',
                                save_dir=f'{data_args.log_dir}/figs_{data_args.model_name}')
            
            xs, ys, wvs, info, loss = trainer.generate_samples(test_dataloader, device=local_rank, num_samples=10)
            print("shapes (xs, ys, wvs, loss): ", xs.shape, ys.shape, wvs.shape, loss.shape)
            plot_reconstruction(xs, ys, info, loss, wv=wvs, num_sampels=10,id_name='source_id', savedir=f'{data_args.log_dir}/figs_{data_args.model_name}')
            
            # Run analysis
            print("\n" + "="*80)
            print("RUNNING AUTOMATED ANALYSIS")
            print("="*80)
                
            analysis_dir = f'{data_args.log_dir}/analysis'
                
            try:
                import sys
                sys.path.append('/home/ilay.kamai/work/MultiDESA/analysis')
                from analyze_svd_features import run_svd_analysis
                
                run_svd_analysis(
                    svd_dir=f"{data_args.log_dir}/svd_features",
                    predictions_csv=f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv",
                    output_dir=analysis_dir,
                    prop_cols=['TEFF']
                )
            except Exception as e:
                print(f"SVD analysis failed: {e}")
                import traceback
                traceback.print_exc()
            
            # Concept Analysis
            try:
                from analyze_concepts import run_concept_analysis
                
                run_concept_analysis(
                    log_dir=data_args.log_dir,
                    output_dir=analysis_dir
                )
            except Exception as e:
                print(f"Concept analysis failed: {e}")
                import traceback
                traceback.print_exc()

            # Isotropy Analysis (SIGReg)
            try:
                sys.path.append('/home/ilay.kamai/work/MultiDESA/analysis')
                from analyze_isotropy import run_isotropy_analysis
                
                run_isotropy_analysis(
                    trainer=trainer,
                    dataloaders={'Test': test_dataloader},
                    device=local_rank,
                    output_dir=f'{analysis_dir}/isotropy',
                    max_iter=getattr(data_args, 'isotropy_max_iter', None),
                    params=['snr', 'TEFF']
                )
            except Exception as e:
                print(f"Isotropy analysis failed: {e}")
                import traceback
                traceback.print_exc()
            
            print("\n" + "="*80)
            print("ALL ANALYSIS COMPLETE!")
            print(f"Results saved to: {analysis_dir}")
            print("="*80)

        exit(0)