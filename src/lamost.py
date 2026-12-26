from __future__ import annotations
import os
# os.system("pip install statsmodels umap-learn pyarrow")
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
from dataset.dataset import SpectraDataset, SpectraTripletsDataset, collate_triplets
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
from util.aggregation import aggregate_lamost_stars, analyze_twins_and_nearest_snr
from postprocess.unimodal import postprocess_spectra, plot_reconstruction
from util.paths import FAME_DATA, FAME_OUT, REPO, load_yaml


MODELS = {'CNNEncoder': CNNEncoder, 'MultiEncoder': MultiEncoder,
            'MultiTaskRegressor': MultiTaskRegressor, 'SpectralViT': SpectralViT,
           'CNNEncoderDecoder': CNNEncoderDecoder,}
# BOUNDS = {'MAX_TEFF' : 7500, 'MIN_TEFF' : 3000, 'MAX_LOGG' : 5.0, 'MIN_LOGG' : 0, 'MAX_FEH' : 0.5, 'MIN_FEH' : -3}


def get_dfs(use_aggregation=True, coord_precision=5, filter_df=False):
    """
    Create train/val/test dataframes with twins and nearest SNR information
    """
    tqdm.pandas(desc="checking FITS existence")
    def file_exists(lamost_id):
        try:
            sdir = str(lamost_id)[:4]
            spectra_filename = f"{FAME_DATA}/lamost/data/{sdir}/{lamost_id}.fits"
            return os.path.exists(spectra_filename)
        except Exception as e:
            print(f"Error in {lamost_id}: ", e)
            return True  # don't hide errors
    try:
        print("reading twins catalog...")
        lamost_catalog = pd.read_parquet(f'{FAME_DATA}/lamost/lamost_afgkm_teff_3000_7500_catalog_updated_twins.parquet')
    except FileNotFoundError as e:
        print('error reading twins catalog: ', e)
        lamost_catalog = pd.read_csv(f'{FAME_DATA}/lamost/lamost_afgkm_teff_3000_7500_catalog_updated.csv')
        lamost_catalog.columns = lamost_catalog.columns.str.replace('combined_', '', regex=False)

        
        print("Applying basic filters...")
        for s in ['snrg', 'snru', 'snrr', 'snri']:
            lamost_catalog = lamost_catalog[lamost_catalog[s] > 0]
        lamost_catalog['snr'] = lamost_catalog[['snrg', 'snru', 'snrr', 'snri']].mean(axis=1)
        lamost_catalog = lamost_catalog.dropna(subset=['teff', 'logg', 'feh'])
        
        if use_aggregation:
            print("Aggregating stars with twins and nearest SNR info...")
            lamost_catalog = aggregate_lamost_stars(lamost_catalog, coord_precision)
            
            # Analyze the results
            analyze_twins_and_nearest_snr(lamost_catalog)
        else:
            print("Using original catalog without aggregation...")
            # Add empty twins and nearest_snr_idx columns for consistency
            lamost_catalog['twins'] = [[obsid] for obsid in lamost_catalog['obsid']]
            lamost_catalog['n_observations'] = 1
            lamost_catalog['nearest_snr_idx'] = np.nan
        
        lamost_catalog.to_parquet(f'{FAME_DATA}/lamost/lamost_afgkm_teff_3000_7500_catalog_updated_twins.parquet')
    
    if filter_df:
        print("filtering df...")
        # Create boolean mask for existing files
        file_exists_mask = lamost_catalog['obsid'].progress_apply(file_exists)
        lamost_catalog = lamost_catalog[file_exists_mask].copy()
        lamost_catalog.to_parquet(f'{FAME_DATA}/lamost/lamost_afgkm_teff_3000_7500_catalog_updated_twins_filtered.parquet')
    
    print("\nNormalizing parameters...")
    print("values ranges: ")
    for c in ['teff', 'logg', 'feh']:
        C = c.upper()
        if c != 'feh':
            lamost_catalog = lamost_catalog[lamost_catalog[c] > 0]
        print(c, lamost_catalog[c].min(), lamost_catalog[c].max(), "nans: ", lamost_catalog[c].isna().sum())
        lamost_catalog[c] = (lamost_catalog[c] - BOUNDS[f'MIN_{C}']) / (BOUNDS[f'MAX_{C}'] - BOUNDS[f'MIN_{C}'])
        print(c, lamost_catalog[c].min(), lamost_catalog[c].max(), "nans: ", lamost_catalog[c].isna().sum())
    
    lamost_catalog['snr'] = lamost_catalog['snr'] / lamost_catalog['snr'].max()
    
    _sky = sky_frames(lamost_catalog, 'lamost', 'obsid', renorm=('snr',))
    if _sky is not None:
        train_df, val_df, test_df = _sky
    else:
        train_df, val_df = train_test_split(lamost_catalog, test_size=0.2, random_state=1234)
        test_df, val_df = train_test_split(val_df, test_size=0.5, random_state=1234)
    
    print("number of samples in train, val, test: ", len(train_df), len(val_df), len(test_df))
    
    if use_aggregation:
        print("Note: Each sample represents a unique star with twins and nearest SNR info")
    
    return train_df, val_df, test_df
  

def get_or_make_splits(cache_dir=f"{FAME_OUT}/cache_splits",
                       use_aggregation=True, coord_precision=5, filter_df=False):
    os.makedirs(cache_dir, exist_ok=True)
    train_pq = os.path.join(cache_dir, "train.parquet")
    val_pq   = os.path.join(cache_dir, "val.parquet")
    test_pq  = os.path.join(cache_dir, "test.parquet")

    if get_rank() == 0:
        # do the expensive work once
        train_df, val_df, test_df = get_dfs(use_aggregation, coord_precision, filter_df)
        train_df.to_parquet(train_pq)
        val_df.to_parquet(val_pq)
        test_df.to_parquet(test_pq)

    # sync all ranks before reading
    if is_dist():
        dist.barrier()

    # everyone loads the same splits
    train_df = pd.read_parquet(train_pq)
    val_df   = pd.read_parquet(val_pq)
    test_df  = pd.read_parquet(test_pq)
    return train_df, val_df, test_df

def get_dataset(df, transforms, args, split='train'):
    if args.causal:
        return SpectraTripletsDataset(
            args.spectra_dir,
                            transforms=transforms, df=df,
                            max_len=args.max_len,
                            target_norm=args.target_norm,
                            id='obsid',
                            labels=args.prediction_labels,
                            twin_strategy='random',
                            cache_dir=f'{REPO}/dataset/.triplet_cache',
                            split_name=split
        )
    return  SpectraDataset(args.spectra_dir,
                            transforms=transforms, df=df,
                            max_len=args.max_len,
                            target_norm=args.target_norm,
                            id='obsid',
                            labels=args.prediction_labels,
                            store_wv=True
                            )

def get_causal_model(args_dir):
    model_args = Container(**load_yaml(args_dir)['CausalModel'])
    conformer_args = Container(**load_yaml(args_dir)['Conformer'])
    physics_model = DualEncoder(model_args, conformer_args=conformer_args)
    noise_model = DualEncoder(model_args, conformer_args=conformer_args)
    decoder = CNNDecoder(model_args)
    model = CausalModel(physics_model, noise_model, decoder, physics_out_dim=model_args.output_dim,
                        num_quantiles=model_args.num_quantiles, noise_out_dim=1)
    model = init_model(model, model_args)
    model_args = {'model_args': model_args.__dict__,
                 'conformer_args': conformer_args.__dict__,}
    return model, model_args


# def get_model(args, args_dir):
#     model_args = Container(**load_yaml(args_dir)[f'{args.model_name}'])
#     conformer_args = Container(**load_yaml(args_dir)['Conformer'])
#     model = MODELS[args.model_name](model_args, conformer_args=conformer_args)
#     model = init_model(model, model_args)
#     model_args = {'model_args': model_args.__dict__,
#                  'conformer_args': conformer_args.__dict__,}
#     return model, model_args

def get_model(args, args_dir):
    model_args = Container(**load_yaml(args_dir)[f'{args.model_name}'])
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
        spec_masked, spec, y, mask, _, info = dataset[i]
        print(f"Sample {i} shapes: spec_masked: {spec_masked.shape}, spec: {spec.shape}")

def test_dataset_samples(dataset, num_iters=100):
    for i in range(num_iters):
        spec_masked, spec, y, mask, _, info = dataset[i]
        print(f"Sample {i} shapes: spec_masked: {spec_masked.shape}, spec: {spec.shape}")


def analyze_triplet_dataset(dataset, num_samples=100):
    """Analyze the triplet dataset statistics"""
    print(f"Analyzing {min(num_samples, len(dataset))} samples from triplet dataset...")
    
    has_twin_count = 0
    has_nearest_count = 0
    parameter_differences = {'twin': [], 'nearest_snr': []}
    
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        metadata = sample['metadata']
        
        if metadata['has_real_twin']:
            has_twin_count += 1
            # Compare parameters between anchor and twin
            anchor_target = sample['anchor']['target']
            twin_target = sample['twin']['target']
            diff = torch.abs(anchor_target - twin_target).mean().item()
            parameter_differences['twin'].append(diff)
        
        if metadata['has_real_nearest']:
            has_nearest_count += 1
            # Compare parameters between anchor and nearest SNR
            anchor_target = sample['anchor']['info']['snr']
            nearest_target = sample['nearest_snr']['info']['snr']
            diff = np.abs(anchor_target - nearest_target)
            parameter_differences['nearest_snr'].append(diff)
    
    print(f"Samples with twins: {has_twin_count}/{num_samples} ({has_twin_count/num_samples*100:.1f}%)")
    print(f"Samples with nearest SNR: {has_nearest_count}/{num_samples} ({has_nearest_count/num_samples*100:.1f}%)")
    
    if parameter_differences['twin']:
        twin_diffs = np.array(parameter_differences['twin'])
        print(f"Twin parameter differences - Mean: {twin_diffs.mean():.4f}, Std: {twin_diffs.std():.4f}")
    
    if parameter_differences['nearest_snr']:
        nearest_diffs = np.array(parameter_differences['nearest_snr'])
        print(f"Nearest SNR parameter differences - Mean: {nearest_diffs.mean():.4f}, Std: {nearest_diffs.std():.4f}")


    

if __name__ == "__main__":

    local_rank, world_size, gpus_per_node = setup()

    # Allow config path + sparsity overrides via CLI or env vars
    import argparse as _ap
    _parser = _ap.ArgumentParser(add_help=False)
    _parser.add_argument('--config', type=str, default=None)
    _parser.add_argument('--cls_l1_weight', type=float, default=None)
    _parser.add_argument('--cls_topk', type=int, default=None)
    _parser.add_argument('--exp_suffix', type=str, default='')
    _cli, _ = _parser.parse_known_args()

    args_dir = _cli.config or os.environ.get(
        'MULTIDESA_CONFIG', f'{REPO}/configs/encoders/lamost_leakfree.yaml')
    _full_cfg = load_yaml(args_dir)
    data_args = Container(**_full_cfg['Data'])

    # Apply sparsity overrides to model config section
    model_section = data_args.model_name if hasattr(data_args, 'model_name') else 'SpectralViT'
    if model_section in _full_cfg:
        if _cli.cls_l1_weight is not None:
            _full_cfg[model_section]['cls_l1_weight'] = _cli.cls_l1_weight
        if _cli.cls_topk is not None:
            _full_cfg[model_section]['cls_topk'] = _cli.cls_topk
        # Write back patched config so get_model() picks it up
        import tempfile as _tf
        _patched = _tf.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, dir='/tmp')
        yaml.dump(_full_cfg, _patched)
        _patched.close()
        args_dir = _patched.name
        if local_rank == 0:
            print(f"[sparse_sweep] Patched config written to {args_dir}")
            print(f"[sparse_sweep] cls_l1_weight={_full_cfg[model_section].get('cls_l1_weight', 0)}, "
                  f"cls_topk={_full_cfg[model_section].get('cls_topk', 0)}")

    # Apply exp_suffix
    if _cli.exp_suffix:
        data_args.exp_name = data_args.exp_name + _cli.exp_suffix
    current_date = datetime.date.today().strftime("%Y-%m-%d")
    job_id = os.environ.get("SLURM_JOB_ID", "nojob")
    os.makedirs(f"{data_args.log_dir}", exist_ok=True)
    os.makedirs(f"{data_args.log_dir}/{current_date}", exist_ok=True)
    os.makedirs(f"{data_args.log_dir}/{current_date}/{job_id}", exist_ok=True)

    data_args.log_dir = f"{data_args.log_dir}/{current_date}/{job_id}"
    setup_rank_logging(data_args, redirect_prints=True)

    # if data_args.test_run:
    #     datetime_dir = f"test_{current_date}"

    # train_df, val_df, test_df = get_dfs(filter_df=True)

    cache_dir = f"{FAME_OUT}/cache_splits/lamost_{datetime.date.today()}_{os.environ.get('SLURM_JOB_ID','nojid')}"
    train_df, val_df, test_df = get_or_make_splits(cache_dir, use_aggregation=True,
                                               coord_precision=5, filter_df=False)
    lamost_transforms = Compose([GeneralSpectrumPreprocessor(
                                rv_norm=True,
                                plot_steps=False,
                                resample=False,
                                continuum_norm=True,),
                                ToTensor()
                            ])


    train_dataset = get_dataset(train_df, lamost_transforms, data_args, split='train')
    val_dataset = get_dataset(val_df, lamost_transforms, data_args, split='val')
    test_dataset = get_dataset(test_df, lamost_transforms, data_args, split='test')

    print("len datasets (train,val,test): ", len(train_dataset), len(val_dataset), len(test_dataset))

    # analyze_triplet_dataset(test_dataset)
    # exit()

    collate_fn = collate_triplets if data_args.causal else collate_with_idx

    # num_workers = infer_num_workers()
    num_workers = 2                      # prove stability first
    pin_memory = True
    prefetch_factor = 1                  # ignored when num_workers=0
    persistent_workers = False

    rank = dist.get_rank()
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
    )
    val_sampler = torch.utils.data.distributed.DistributedSampler(
        val_dataset,   num_replicas=world_size, rank=rank, shuffle=False, drop_last=True
    )
    test_sampler = torch.utils.data.distributed.DistributedSampler(
        test_dataset,  num_replicas=world_size, rank=rank, shuffle=False, drop_last=True
    )

    train_dataloader = DataLoader(train_dataset,
                                batch_size=int(data_args.batch_size), \
                                num_workers=num_workers,
                                collate_fn=collate_fn,
                                sampler=train_sampler,
                                prefetch_factor=prefetch_factor,
                                persistent_workers=persistent_workers,
                                pin_memory=pin_memory,
                                drop_last=True,
                                timeout=120)


    val_dataloader = DataLoader(val_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_fn,
                                sampler=val_sampler, 
                                num_workers=num_workers,
                                prefetch_factor=prefetch_factor,
                                persistent_workers=persistent_workers,
                                pin_memory=pin_memory,
                                drop_last=True)

    test_dataloader = DataLoader(test_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_fn,
                                sampler=test_sampler,
                                num_workers=num_workers,
                                prefetch_factor=prefetch_factor,
                                persistent_workers=persistent_workers,
                                pin_memory=pin_memory,
                                drop_last=True)
    # print("examining train dataloader...")
    # pbar = tqdm(enumerate(train_dataloader))
    # for i, batch in pbar:
    #     pass
    #     # if i % 100 == 0:
    #     #     batc, indices = batch
    #     #     print(i, batch[0].shape)
    # print("finished!")
    
    if data_args.causal:
        model, model_args = get_causal_model(args_dir)
    else:
        model, model_args = get_model(data_args, args_dir)
    model = model.to(local_rank)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters lamost model: {num_params}")

    optim_args = Container(**load_yaml(args_dir)['Optimization'])
    loss_fn = CQR(quantiles=optim_args.quantiles, reduction='none')
    ssl_loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(optim_args.max_lr), weight_decay=float(optim_args.weight_decay))
    scaler = GradScaler()
    if data_args.causal:
        trainer = CausalTrainer(model=model, optimizer=optimizer,
                            criterion=loss_fn, ssl_criterion=ssl_loss_fn,
                            output_dim=len(data_args.prediction_labels), scaler=scaler, grad_clip=True,
                        scheduler=None, train_dataloader=train_dataloader,
                        val_dataloader=val_dataloader, device=local_rank, num_quantiles=len(optim_args.quantiles),
                            log_path=data_args.log_dir, range_update=None, save_aux_loss=False,
                                    accumulation_step=1, max_iter=np.inf, exp_name=data_args.exp_name)
    else:
        trainer = MaskedRegressorTrainer(model=model, optimizer=optimizer,
                                criterion=loss_fn, ssl_criterion=ssl_loss_fn,
                                output_dim=len(data_args.prediction_labels), scaler=scaler, grad_clip=True,
                            scheduler=None, train_dataloader=train_dataloader,
                            val_dataloader=val_dataloader, device=local_rank, num_quantiles=len(optim_args.quantiles),
                                log_path=data_args.log_dir, range_update=None, meta_names=data_args.meta_labels, use_meta=data_args.use_meta,
                                        accumulation_step=1, max_iter=float(os.environ.get('MAX_ITER', 'inf')), w_name='snr', save_aux_loss=False,   # MAX_ITER = smoke cap, batches per epoch
                                  exp_name=f'{data_args.exp_name}_{data_args.model_name}',
                                  ssl_weight=float(getattr(data_args, 'ssl_weight', 0.5)))   # 1.0 = SSL only (no label loss)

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
    
    config_save_path = f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}'_complete_config.yaml"
    with open(config_save_path, "w") as config_file:
        json.dump(complete_config, config_file, indent=2, default=str)

    print(f"Configuration (with model structure) saved at {config_save_path}.")

    if data_args.mode == 'train':

        fit_res = trainer.fit(num_epochs=data_args.num_epochs, device=local_rank,
                            early_stopping=40, best='loss', conf=True) 
        output_filename = f'{data_args.log_dir}/{datetime_dir}/{data_args.exp_name}_{data_args.model_name}_{exp_num}.json'
        with open(output_filename, "w") as f:
            json.dump(fit_res, f, indent=2)
        fig, axes = plot_fit(fit_res, legend=exp_num, train_test_overlay=True)
        plt.savefig(f"{data_args.log_dir}/{datetime_dir}/fit_{model_name}_spectra_decode_{exp_num}.png")
        plt.clf()

    if data_args.mode == 'postproccess':
        print(f"loading featuers and dataframe from {data_args.postprocess_dir}...")
        data_args.log_dir = data_args.postprocess_dir 
        features_test = np.load(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy")
        df = pd.read_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")

    else:
        trainer.max_iter = 300
        print("len val/test/train dataloader: ", len(val_dataloader), len(test_dataloader), len(train_dataloader))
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
                                                id_name='obsid')
            df.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv", index=False)
            print(f'predictions with shape: {df.shape} saved in', f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")

            # Save validation predictions (for analysis)
            df_val = save_predictions_to_dataframe(preds_val, targets_val, info_val,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                id_name='obsid')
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
        postprocess_spectra(df, features_test, ['teff', 'logg', 'feh', 'snr'], color_col='snr', snr_col='snr',
                            save_dir=f'{data_args.log_dir}/figs_{data_args.model_name}')
        
        xs, ys, wvs, info, loss = trainer.generate_samples(test_dataloader, device=local_rank, num_samples=10)
        print("shapes (xs, ys, wvs, loss): ", xs.shape, ys.shape, wvs.shape, loss.shape)
        plot_reconstruction(xs, ys, info, loss, wv=wvs, num_sampels=10,id_name='obsid', savedir=f'{data_args.log_dir}/figs_{data_args.model_name}')
        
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
                prop_cols=['teff', 'logg', 'feh']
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
                params=['snr', 'teff', 'logg', 'feh']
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
