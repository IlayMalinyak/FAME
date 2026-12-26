from __future__ import annotations
import os
# os.system("pip install mamba-ssm[causal-conv1d]")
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
print("running from ", ROOT_DIR) 

from transforms.transforms import *
from dataset.dataset import SpectraDataset
from nn.astroconf import AstroEncoderDecoder
from nn.models import *
from nn.spectra_models import *
from nn.train import *
from nn.utils import init_model, load_checkpoints_ddp, load_scheduler
from nn.scheduler import WarmupScheduler
from nn.optim import QuantileLoss, CQR
from util.utils import *
from util.sky_split import sky_frames
from util.scalars import *
from postprocess.unimodal import postprocess_spectra, plot_reconstruction
from util.paths import FAME_DATA, REPO, load_yaml

MODELS = {'CNNEncoder': CNNEncoder, 'MultiEncoder': MultiEncoder,
            'MultiTaskRegressor': MultiTaskRegressor, 'SpectralViT': SpectralViT,
            'SpectralViT2': SpectralViT2,
            'DualAxisTransformer': DualAxisTransformer,
            'SpectralUNetAxial': SpectralUNetAxial,
           'CNNEncoderDecoder': CNNEncoderDecoder,}
# BOUNDS = {'MAX_TEFF' : 7500, 'MIN_TEFF' : 3000, 'MAX_LOGG' : 5.0, 'MIN_LOGG' : 0, 'MAX_FE_H' : 0.5, 'MIN_FE_H' : -3}

def get_dfs(filter_df=True, n_samples=None, labels=None):
    apogee_catalog = pd.read_csv(f'{FAME_DATA}/apogee/allStar-dr17-synspec_rev1.csv')
    apogee_catalog = apogee_catalog[apogee_catalog['SNR'] > 0]
    apogee_catalog = apogee_catalog[(apogee_catalog['TEFF'] <= 7500) & (apogee_catalog['TEFF'] >= 3000)]
    print("apogee columns: ", apogee_catalog.columns)
    apogee_catalog['APOGEE_ID'] = apogee_catalog['APOGEE_ID'].apply(
        lambda x: x[2:-1] if isinstance(x, str) and x.startswith("b'") and x.endswith("'") else x)
    
    print("Filtering for existing spectra files...")
    def file_exists(apogee_id):
        spectra_filename = f"{FAME_DATA}/apogee/data/aspcapStar-dr17-{apogee_id}.fits"
        return os.path.exists(spectra_filename)

    if filter_df:
        # Create boolean mask for existing files
        file_exists_mask = apogee_catalog['APOGEE_ID'].apply(file_exists)
        
        print(f"Original dataset size: {len(apogee_catalog)}")
        print(f"Files found: {file_exists_mask.sum()}")
        print(f"Files missing: {(~file_exists_mask).sum()}")
        
        # Filter the catalog
        apogee_catalog = apogee_catalog[file_exists_mask].copy()
        print(f"Filtered dataset size: {len(apogee_catalog)}")
        
        # Apply additional quality filters (optional)
        # Filter out samples with bad quality flags
        if 'ASPCAPFLAG' in apogee_catalog.columns:
            # ASPCAPFLAG bits for bad samples (common problematic flags)
            bad_flags = [
                0,   # TEFF_WARN
                1,   # LOGG_WARN  
                # 2,   # VMICRO_WARN
                # 3,   # M_H_WARN
                # 4,   # ALPHA_M_WARN
                # 5,   # C_M_WARN
                # 6,   # N_M_WARN
                # 7,   # STAR_WARN
                # 23,  # NO_ASPCAP_RESULT
            ]
            
            # Create mask for samples without critical bad flags
            good_quality_mask = True
            for flag_bit in bad_flags:
                good_quality_mask &= ((apogee_catalog['ASPCAPFLAG'] & (1 << flag_bit)) == 0)
            
            print(f"Samples before quality filtering: {len(apogee_catalog)}")
            apogee_catalog = apogee_catalog[good_quality_mask].copy()
            print(f"Samples after quality filtering: {len(apogee_catalog)}")
    
    # # Filter out samples with NaN values in key parameters
    key_params = list(labels) if labels else ['TEFF', 'LOGG', 'FE_H']
    # key_params = ['TEFF']

    # Per-element quality gate for [X/Fe] abundance labels: ASPCAP per-element
    # flag != 0, non-finite, or |X/Fe| >= 2 (unphysical) -> NaN. NaN targets get
    # zero loss in MaskedRegressorTrainer, so sparse labels are fine.
    abund_params = [c for c in key_params if c.endswith('_FE') and c != 'FE_H']
    for c in abund_params:
        if c not in apogee_catalog.columns:
            raise KeyError(f"abundance label {c} not in allStar catalog")
        vals = apogee_catalog[c].to_numpy(dtype='float64')
        bad = ~np.isfinite(vals) | (np.abs(vals) >= 2.0)
        flag_col = f'{c}_FLAG'
        if flag_col in apogee_catalog.columns:
            flags = pd.to_numeric(apogee_catalog[flag_col], errors='coerce').fillna(1)
            bad |= flags.to_numpy(dtype='int64') != 0
        apogee_catalog[c] = np.where(bad, np.nan, vals)
        print(f"{c}: {int(np.isfinite(apogee_catalog[c]).sum())} good labels after flag/range gating")
    # before_nan_filter = len(apogee_catalog)
    # apogee_catalog = apogee_catalog.dropna(subset=key_params)
    # print(f"Samples after NaN filtering: {len(apogee_catalog)} (removed {before_nan_filter - len(apogee_catalog)})")
    
    # Normalize parameters
    print("Parameter value ranges after normalization:")
    for c in key_params:
        # apogee_catalog[c] = apogee_catalog[c] / 5778
        apogee_catalog[c] = (apogee_catalog[c] - BOUNDS[f'MIN_{c}']) / (BOUNDS[f'MAX_{c}'] - BOUNDS[f'MIN_{c}'])
        print(f"{c}: {apogee_catalog[c].min():.3f} to {apogee_catalog[c].max():.3f}, NaNs: {apogee_catalog[c].isna().sum()}")
    
    # Normalize SNR
    apogee_catalog['SNR_norm'] = apogee_catalog['SNR'] / apogee_catalog['SNR'].max()

    if n_samples is not None:
        if n_samples < 1:
            n_samples = int(n_samples * len(apogee_catalog))
        apogee_catalog = apogee_catalog.sample(n_samples)
    
    # Split the data
    _sky = sky_frames(apogee_catalog, 'apogee', 'APOGEE_ID', renorm=('SNR_norm',))
    if _sky is not None:
        train_df, val_df, test_df = _sky
    else:
        train_df, val_df = train_test_split(apogee_catalog, test_size=0.2, random_state=1234)
        test_df, val_df = train_test_split(val_df, test_size=0.5, random_state=1234)

    print()
    
    return train_df, val_df, test_df


def check_bad_pixels_info(sample_apogee_id):
    """
    Check what bad pixel/quality information is available in APOGEE spectra files
    """
    from astropy.io import fits
    
    spectra_filename = f"{FAME_DATA}/apogee/data/aspcapStar-dr17-{sample_apogee_id}.fits"
    
    if not os.path.exists(spectra_filename):
        print(f"File not found: {spectra_filename}")
        return
    
    with fits.open(spectra_filename) as hdul:
        print("Available HDUs:")
        hdul.info()
        
        # Check for bad pixel masks or error arrays
        for i, hdu in enumerate(hdul):
            if hdu.data is not None:
                print(f"\nHDU {i} ({hdu.name}): shape = {hdu.data.shape}")
                if hdu.header:
                    print("Key headers:")
                    for key in ['BUNIT', 'EXTNAME', 'COMMENT']:
                        if key in hdu.header:
                            print(f"  {key}: {hdu.header[key]}")

def get_dataset(df, transforms, args):
    return  SpectraDataset(args.data_dir,
                            transforms=transforms, df=df,
                            max_len=args.max_len,
                            target_norm=args.target_norm,
                            id='APOGEE_ID',
                            labels=args.prediction_labels)

def get_model(args, args_dir):
    model_args = Container(**load_yaml(args_dir)[f'{args.model_name}'])
    resume_ckpt = getattr(args, 'resume_ckpt', '')
    if resume_ckpt:
        # Spot-requeue warm resume: load the interrupted run's best weights
        # regardless of the config's load_checkpoint setting.
        model_args.load_checkpoint = True
        model_args.checkpoint_path = resume_ckpt
    if args.use_meta:
        assert model_args.meta_dim == len(args.meta_labels), 'inconsistent meta dims'
    conformer_args = Container(**load_yaml(args_dir)['Conformer'])
    model = MODELS[args.model_name](model_args, transformer_args=conformer_args)
    model = init_model(model, model_args)
    model_args = {'model_args': model_args.__dict__,
                 'conformer_args': conformer_args.__dict__,}
    return model, model_args

def test_dataset_samples(dataset, num_iters=100):
    for i in range(num_iters):
        data = dataset[i]
        print(data)
        if len(data) == 2:
            data, indices = data
        spec_masked, spec, y, mask, _, info = data
        print(f"Sample {i} shapes: spec_masked: {spec_masked.shape}, spec: {spec.shape}")
    

if __name__ == "__main__":

    local_rank, world_size, gpus_per_node = setup()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('config', nargs='?',
                        default=f'{REPO}/configs/encoders/apogee_leakfree.yaml')
    parser.add_argument('--resume-ckpt', default=os.environ.get('RESUME_CKPT', ''))
    cli = parser.parse_args()
    args_dir = cli.config
    data_args = Container(**load_yaml(args_dir)['Data'])
    if cli.resume_ckpt and os.path.exists(cli.resume_ckpt):
        # Spot-requeue warm resume: keep writing into the interrupted run's dir
        # and warm-start from its best checkpoint (optimizer state restarts fresh).
        data_args.resume_ckpt = cli.resume_ckpt
        data_args.log_dir = os.path.dirname(cli.resume_ckpt)
        print(f"[resume] warm-start from {cli.resume_ckpt}; log_dir={data_args.log_dir}")
    else:
        data_args.resume_ckpt = ''
        current_date = datetime.date.today().strftime("%Y-%m-%d-%H-%M")
        os.makedirs(f"{data_args.log_dir}", exist_ok=True)
        os.makedirs(f"{data_args.log_dir}/{current_date}", exist_ok=True)
        data_args.log_dir = f"{data_args.log_dir}/{current_date}"

    # if data_args.test_run:
    #     datetime_dir = f"test_{current_date}"

    train_df, val_df, test_df = get_dfs(filter_df=False, labels=data_args.prediction_labels)
    apogee_transforms = Compose([GeneralSpectrumPreprocessor(
                                wavelength_sections=[(15140, 15800), (15850, 16410), (16470, 16960)],
                                rv_norm=False,
                                plot_steps=False,
                                resample=False,
                                continuum_norm=False,),
                                ToTensor()
                            ])

    train_dataset = get_dataset(train_df, apogee_transforms, data_args)
    val_dataset = get_dataset(val_df, apogee_transforms, data_args)
    test_dataset = get_dataset(test_df, apogee_transforms, data_args)

    test_dataset_samples(train_dataset, num_iters=100)

    num_workers = infer_num_workers()

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=local_rank)
    train_dataloader = DataLoader(train_dataset,
                                batch_size=int(data_args.batch_size), \
                                num_workers=num_workers,
                                collate_fn=collate_with_idx,
                                sampler=train_sampler,
                                drop_last=True)


    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=local_rank)
    val_dataloader = DataLoader(val_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_with_idx,
                                sampler=val_sampler, \
                                num_workers=num_workers,
                                drop_last=True)

    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, num_replicas=world_size, rank=local_rank)
    test_dataloader = DataLoader(test_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_with_idx,
                                sampler=test_sampler, \
                                num_workers=num_workers,
                                drop_last=True)

    print("datasets sizes: ", len(train_dataset), len(val_dataset), len(test_dataset))
    
    model, model_args = get_model(data_args, args_dir)
    model = model.to(local_rank)
    print("decoder : ", model.decoder)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters apogee model: {num_params}")

    optim_args = Container(**load_yaml(args_dir)['Optimization'])
    loss_fn = CQR(quantiles=optim_args.quantiles, reduction='none')
    ssl_loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(optim_args.max_lr), weight_decay=float(optim_args.weight_decay))

    # Opt-in LR scheduler. Historically this script hardcoded scheduler=None, i.e.
    # a constant lr (which is why warmup_pct/steps_per_epoch in the configs were
    # inert). Configs WITHOUT an Optimization.scheduler key keep exactly that
    # behaviour; only a config that names one gets a scheduler. Needed for the
    # large-effective-batch multi-node runs, where starting cold at the scaled lr
    # is the classic way to diverge in the first few hundred steps.
    scheduler = None
    _sched_name = getattr(optim_args, 'scheduler', 'none')
    if _sched_name and _sched_name != 'none':
        scheduler = load_scheduler(optimizer, train_dataloader, world_size, optim_args, data_args)
        if local_rank == 0:
            print(f"[sched] {_sched_name} -> {scheduler}")

    trainer = MaskedRegressorTrainer(model=model, optimizer=optimizer,
                            criterion=loss_fn, ssl_criterion=ssl_loss_fn,
                            output_dim=len(data_args.prediction_labels), scaler=None,
                        scheduler=scheduler, train_dataloader=train_dataloader,
                        val_dataloader=val_dataloader, device=local_rank, num_quantiles=len(optim_args.quantiles),
                            log_path=data_args.log_dir, range_update=None,
                                    accumulation_step=1, max_iter=float(os.environ.get('MAX_ITER', 'inf')), w_name='SNR_norm',   # MAX_ITER = smoke cap, batches per epoch
                                    ssl_weight=float(getattr(data_args, 'ssl_weight', 0.5)),   # 1.0 = SSL only (no label loss)
                                    meta_names=data_args.meta_labels, use_meta=data_args.use_meta,
                                    # Opt-in: drop zero-padding / chip-gap pixels from the
                                    # reconstruction loss (~14% of the APOGEE target).
                                    ssl_ignore_zeros=getattr(data_args, 'ssl_ignore_zeros', False),
                             exp_name=f'{data_args.exp_name}_{data_args.model_name}',) 

    complete_config = {
    "data_args": data_args.__dict__,
    "model_args": model_args,
    "num_params": num_params,
    "model_structure": str(model),
    "trainer": trainer.__dict__,
    "loss_fn": str(loss_fn),
    "optim_args": optim_args.__dict__,
    "optimizer": str(optimizer)
    }
    
    config_save_path = f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_complete_config.yaml"
    with open(config_save_path, "w") as config_file:
        json.dump(complete_config, config_file, indent=2, default=str)

    print(f"Configuration (with model structure) saved at {config_save_path}.")

    if data_args.mode == 'train':

        # ── Resume continuity ──
        # Weight reload happens in get_model (RESUME_CKPT). Here we restore the
        # epoch counter + history so that (a) the periodic {exp_name}.json dump
        # appends instead of overwriting the pre-preemption curve, and (b) fit()
        # restores min_loss and therefore does NOT clobber a better <exp>.pth on
        # the first post-resume validation epoch.
        start_epoch = 0
        if getattr(data_args, 'resume_ckpt', ''):
            # NOTE: the trainer's exp_name is '<exp>_<model>' (see Trainer ctor below),
            # so its per-epoch history dump is '<exp>_<model>.json' — NOT '<exp>.json'.
            results_json = f'{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}.json'
            if os.path.exists(results_json) and os.path.getsize(results_json) > 0:
                try:
                    with open(results_json) as f:
                        trainer._prev_results = json.load(f)
                    start_epoch = len(trainer._prev_results.get('epochs', []))
                    print(f"[resume] loaded {results_json}; continuing from epoch {start_epoch}")
                except json.JSONDecodeError as e:
                    print(f"[resume] {results_json} is corrupt ({e}); history restarts, weights kept")
            else:
                print(f"[resume] no history at {results_json}; weights-only resume")
        remaining_epochs = max(1, data_args.num_epochs - start_epoch)

        fit_res = trainer.fit(num_epochs=remaining_epochs, device=local_rank,
                            early_stopping=40, best='loss', start_epoch=start_epoch, conf=True)
        output_filename = f'{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_results.json'
        with open(output_filename, "w") as f:
            json.dump(fit_res, f, indent=2)
        fig, axes = plot_fit(fit_res, legend=data_args.exp_name, train_test_overlay=True)
        plt.savefig(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_fit.png")
        plt.clf()
    
    if data_args.mode == 'postproccess':
        print(f"loading featuers and dataframe from {data_args.postprocess_dir}...")
        data_args.log_dir = data_args.postprocess_dir 
        features_test = np.load(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy")
        df = pd.read_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")

    else:
        print("len val/test/train dataloader: ", len(val_dataloader), len(test_dataloader), len(train_dataloader))
        # trainer.max_iter = 100
        preds_val, targets_val, features_val, info_val, val_loss = trainer.predict(val_dataloader, device=local_rank)
        print("val loss: ", val_loss)
        preds, targets, features_test, info, test_loss = trainer.predict(test_dataloader, device=local_rank)
        print("test loss: ", test_loss)
        if world_size > 1:
            preds_val, targets_val, features_val, info_val = aggregate_predictions(
                preds_val, targets_val, features_val, info_val, device=local_rank
            )
            preds, targets, features_test, info = aggregate_predictions(
                preds, targets, features_test, info, device=local_rank
            )

        if local_rank == 0:

            low_q = preds[:, :, 0] 
            high_q = preds[:, :, -1]
            print("before: ", low_q[0,0], high_q[0,0])
            coverage = np.mean((targets >= low_q) & (targets <= high_q))
            print('coverage: ', coverage)


            cqr_errs = loss_fn.calibrate(preds_val, targets_val)
            print(targets.shape, preds.shape)
            preds_cqr = loss_fn.predict(preds, cqr_errs)

            low_q = preds_cqr[:, :, 0]
            high_q = preds_cqr[:, :, -1]
            print(preds_cqr.shape)
            print(low_q[:10,0])
            print(high_q[:10,0])
            coverage = np.mean((targets >= low_q) & (targets <= high_q))
            print('coverage after calibration: ', coverage)
            
            df = save_predictions_to_dataframe(preds_cqr, targets, info,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                id_name='APOGEE_ID')
            df.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv", index=False)
            print(f'predictions with shape: {df.shape} saved in', f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")

            # Save validation predictions (for analysis)
            df_val = save_predictions_to_dataframe(preds_val, targets_val, info_val,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                id_name='APOGEE_ID')
            df_val.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_val_preds.csv", index=False)
            print(f'validation predictions with shape: {df_val.shape} saved in', f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_val_preds.csv")

            # Save features
            np.save(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy", features_test)
            print(f"features with shape {features_test.shape} saved in ", f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy")
            
            np.save(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_val_features.npy", features_val)
            print(f"validation features with shape {features_val.shape} saved in ", f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_val_features.npy")
            
            # Compute and save SVD analysis on features
            print("\nComputing SVD on features...")
            svd_dir = f"{data_args.log_dir}/svd_features"
            os.makedirs(svd_dir, exist_ok=True)
            
            # Test set SVD
            U_test, S_test, Vt_test = np.linalg.svd(features_test, full_matrices=False)
            np.save(f"{svd_dir}/U_test.npy", U_test)
            np.save(f"{svd_dir}/S_test.npy", S_test)
            np.save(f"{svd_dir}/Vt_test.npy", Vt_test)
            print(f"Test SVD shapes: U={U_test.shape}, S={S_test.shape}, Vt={Vt_test.shape}")
            
            # Validation set SVD
            U_val, S_val, Vt_val = np.linalg.svd(features_val, full_matrices=False)
            np.save(f"{svd_dir}/U_val.npy", U_val)
            np.save(f"{svd_dir}/S_val.npy", S_val)
            np.save(f"{svd_dir}/Vt_val.npy", Vt_val)
            print(f"Val SVD shapes: U={U_val.shape}, S={S_val.shape}, Vt={Vt_val.shape}")
            print(f"Saved SVD analysis to {svd_dir}/")


    if local_rank == 0:
        print("postprocessing...")
        # Derive the plotted properties from the config instead of a hardcoded
        # 3-label list, so an abundance-supervised model (12 labels) gets one
        # pred-vs-true figure per label. Identical to the old behaviour for the
        # original TEFF/LOGG/FE_H config.
        plot_cols = list(data_args.prediction_labels) + ['SNR']
        postprocess_spectra(df, features_test, plot_cols, color_col='SNR',
                            save_dir=f'{data_args.log_dir}/figs_{data_args.model_name}')
        
        xs, ys, wvs, info, loss = trainer.generate_samples(test_dataloader, device=local_rank, num_samples=10)
        print("shapes (xs, ys, wvs, loss): ", xs.shape, ys.shape, wvs.shape, loss.shape)
        plot_reconstruction(xs, ys, info, loss, wv=wvs, num_sampels=10, savedir=f'{data_args.log_dir}/figs_{data_args.model_name}')
        
        # Run analysis
        print("\n" + "="*80)
        print("RUNNING AUTOMATED ANALYSIS")
        print("="*80)
        
        analysis_dir = f'{data_args.log_dir}/analysis'
        
        # SVD Analysis
        try:
            import sys
            sys.path.append(f'{REPO}/analysis')
            from analyze_svd_features import run_svd_analysis
            
            run_svd_analysis(
                svd_dir=f"{data_args.log_dir}/svd_features",
                predictions_csv=f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv",
                output_dir=analysis_dir,
                prop_cols=list(data_args.prediction_labels)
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
        
        # Isotropy Analysis
        try:
            sys.path.append(f'{REPO}/analysis')
            from analyze_isotropy import run_isotropy_analysis
            
            run_isotropy_analysis(
                trainer=trainer,
                dataloaders={'Test': test_dataloader},
                device=local_rank,
                output_dir=f'{analysis_dir}/isotropy',
                max_iter=getattr(data_args, 'isotropy_max_iter', None),
                params=['SNR'] + list(data_args.prediction_labels)
            )
        except Exception as e:
            print(f"Isotropy analysis failed: {e}")
            import traceback
            traceback.print_exc()

        print("\n" + "="*80)
        print("ALL ANALYSIS COMPLETE!")
        print(f"Results saved to: {analysis_dir}")
        print("="*80)

    

