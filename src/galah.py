from __future__ import annotations
import os
import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Subset
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import h5py
import glob
import matplotlib.pyplot as plt
import yaml
import json
import datetime
import sys
from os import path
from astropy.io import fits

ROOT_DIR = path.dirname(path.dirname(path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from transforms.transforms import *
from dataset.dataset import SpectraDataset
from nn.models import *
from nn.spectra_models import *
from nn.train import *
from nn.utils import init_model
from nn.optim import CQR
from util.utils import *
from util.sky_split import sky_frames
from util.scalars import *
from postprocess.unimodal import postprocess_spectra, plot_reconstruction
from util.paths import FAME_DATA, FAME_OUT, REPO, load_yaml

MODELS = {'CNNEncoder': CNNEncoder, 'MultiEncoder': MultiEncoder,
            'MultiTaskRegressor': MultiTaskRegressor, 'SpectralViT': SpectralViT,
            'SpectralViT2': SpectralViT2,
            'DualAxisTransformer': DualAxisTransformer,
            'SpectralUNetAxial': SpectralUNetAxial,
           'CNNEncoderDecoder': CNNEncoderDecoder,}

def get_dfs(filter_df=True, n_samples=None, labels=None):
    cat_path = f'{FAME_DATA}/galah/data/galah_dr4_allstar_240705.fits'
    
    print(f"Loading GALAH ALLSTAR catalog from {cat_path}...")
    
    # Load FITS data and convert to pandas mapping
    with fits.open(cat_path) as hdul:
        data = hdul[1].data
        # Select only required columns to save memory
        required_cols = ['sobject_id', 'gaiadr3_source_id', 'teff', 'logg', 'fe_h', 'ra', 'dec',
                         'snr_px_ccd1', 'snr_px_ccd2', 'snr_px_ccd3', 'snr_px_ccd4', 'vbroad', 'vsini']
        # [X/Fe] abundance labels (lowercase x_fe in the DR4 allstar) + their
        # per-element quality flags + the global spectroscopic flag.
        abund_cols = [l.lower() for l in (labels or []) if l.lower().endswith('_fe')]
        if abund_cols:
            required_cols += abund_cols + [f'flag_{c}' for c in abund_cols] + ['flag_sp']
        available_cols = [c for c in required_cols if c in data.columns.names]
        
        # Astropy structured arrays default to big-endian. Pandas requires native byte order on most linux hosts
        dict_data = {}
        for col in available_cols:
            arr = data[col]
            if arr.dtype.byteorder == '>':
                arr = arr.byteswap().view(arr.dtype.newbyteorder('='))
            dict_data[col] = arr
            
        galah_catalog = pd.DataFrame(dict_data)
        
        # Byte strings in FITS tables need decoding for clean matching
        for col in galah_catalog.select_dtypes([object]).columns:
            galah_catalog[col] = galah_catalog[col].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)

    # Clean missing RA/DEC for healpix lookup
    galah_catalog = galah_catalog.dropna(subset=['ra', 'dec']).copy()
    
    # ---------------------------------------------------------
    # QUICK SCAN TO ONLY INCLUDE SAMPLES WE HAVE DOWNLOADED
    # ---------------------------------------------------------
    hdf5_dir = f'{FAME_DATA}/galah/data/hdf5'
    h5_files = glob.glob(os.path.join(hdf5_dir, '*.h5'))
    available_sobject_ids = set()
    if not h5_files:
        print(f"Warning: No valid `.h5` files found inside `{hdf5_dir}`. Check your path!")
    for h5f in h5_files:
        try:
            with h5py.File(h5f, 'r') as f:
                available_sobject_ids.update(f.keys())
        except Exception:
            pass
            
    if available_sobject_ids:
        # Convert to same string representation for comparison
        galah_catalog['sobject_id_str'] = galah_catalog['sobject_id'].astype(str)
        # trim any .0 floats just in case
        galah_catalog['sobject_id_str'] = galah_catalog['sobject_id_str'].apply(lambda x: x[:-2] if x.endswith('.0') else x)
        
        initial_len = len(galah_catalog)
        galah_catalog = galah_catalog[galah_catalog['sobject_id_str'].isin(available_sobject_ids)].copy()
        galah_catalog = galah_catalog.drop(columns=['sobject_id_str'])
        print(f"Filtered catalog down from {initial_len} to {len(galah_catalog)} locally available samples.")
    else:
        print("Warning: No hdf5 files found! The dataset will be empty and crash.")
        
    # Calculate unified SNR by averaging across the available CCD bands
    snr_cols = [c for c in ['snr_px_ccd1', 'snr_px_ccd2', 'snr_px_ccd3', 'snr_px_ccd4'] if c in galah_catalog.columns]
    if snr_cols:
         galah_catalog['snr'] = galah_catalog[snr_cols].mean(axis=1)
         galah_catalog['SNR_norm'] = galah_catalog['snr'] / (galah_catalog['snr'].max() + 1e-8)
         
    # Rename fe_h to feh to match uniform parameter standard across models
    if 'fe_h' in galah_catalog.columns:
         galah_catalog = galah_catalog.rename(columns={'fe_h': 'feh'})
    if 'vbroad' in galah_catalog.columns and 'vsini' not in galah_catalog.columns:
         galah_catalog = galah_catalog.rename(columns={'vbroad': 'vsini'})

    key_params = [l.lower() for l in labels] if labels else ['teff', 'logg', 'feh', 'vsini']

    # Per-element quality gate for [X/Fe] labels: flag_x_fe != 0, flag_sp != 0,
    # non-finite, or |X/Fe| >= 2 (unphysical) -> NaN. NaN targets get zero loss
    # in MaskedRegressorTrainer, so sparse labels are fine.
    abund_params = [c for c in key_params if c.endswith('_fe')]
    flag_sp_bad = None
    if abund_params and 'flag_sp' in galah_catalog.columns:
        flag_sp_bad = pd.to_numeric(galah_catalog['flag_sp'], errors='coerce').fillna(1).to_numpy() != 0
    for c in abund_params:
        if c not in galah_catalog.columns:
            raise KeyError(f"abundance label {c} not in GALAH allstar catalog")
        vals = galah_catalog[c].to_numpy(dtype='float64')
        bad = ~np.isfinite(vals) | (np.abs(vals) >= 2.0)
        fc = f'flag_{c}'
        if fc in galah_catalog.columns:
            bad |= pd.to_numeric(galah_catalog[fc], errors='coerce').fillna(1).to_numpy() != 0
        if flag_sp_bad is not None:
            bad |= flag_sp_bad
        galah_catalog[c] = np.where(bad, np.nan, vals)
        print(f"{c}: {int(np.isfinite(galah_catalog[c]).sum())} good labels after flag/range gating")
    
    available_keys = [k for k in key_params if k in galah_catalog.columns]
    print(f"Total entries in GALAH catalog: {len(galah_catalog)}")
    labeled_count = galah_catalog[available_keys].dropna().shape[0]
    print(f"Supervised samples (non-NaN labels): {labeled_count} ({labeled_count/len(galah_catalog):.1%})")
    
    # Normalize parameters using standard BOUNDS
    print("Parameter value ranges after normalization:")
    for c in available_keys:
        min_b = BOUNDS[f'MIN_{c.upper()}']
        max_b = BOUNDS[f'MAX_{c.upper()}']
        
        galah_catalog.loc[:, c] = (galah_catalog[c] - min_b) / (max_b - min_b)
        print(f"{c}: {galah_catalog[c].min():.3f} to {galah_catalog[c].max():.3f}, NaNs: {galah_catalog[c].isna().sum()}")

    if n_samples is not None:
        if n_samples < 1:
            n_samples = int(n_samples * len(galah_catalog))
        galah_catalog = galah_catalog.sample(n_samples)
    
    # Split the data
    _sky = sky_frames(galah_catalog, 'galah', 'sobject_id', renorm=('SNR_norm',))
    if _sky is not None:
        train_df, val_df, test_df = _sky
    else:
        train_df, val_df = train_test_split(galah_catalog, test_size=0.2, random_state=1234)
        test_df, val_df = train_test_split(val_df, test_size=0.5, random_state=1234)

    return train_df, val_df, test_df

def get_dataset(df, transforms, args):
    # For GALAH dataset, data_dir must point to the HDF5 dir
    data_dir = args.data_dir
    if not data_dir.endswith('hdf5'):
        data_dir = os.path.join(data_dir, 'hdf5')
        
    return SpectraDataset(data_dir,
                            transforms=transforms, df=df,
                            max_len=args.max_len,
                            target_norm=args.target_norm,
                            id='sobject_id',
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
    model_args_dict = {'model_args': model_args.__dict__,
                 'conformer_args': conformer_args.__dict__}
    return model, model_args_dict

def test_dataset_samples(dataset, num_iters=100):
    print("Testing data loader logic and plotting samples...")
    save_dir = f'{FAME_OUT}/images'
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
        # Use sobject_id for title if available
        source_id = info.get('sobject_id', i)
        plt.title(f"GALAH Spectrum Sample (Source ID: {source_id})")
        plt.legend()
        plt.tight_layout()
        save_path = os.path.join(save_dir, f'galah_sample_{i}.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved plot to {save_path}")

if __name__ == "__main__":
    local_rank, world_size, gpus_per_node = setup()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('config', nargs='?',
                        default=f'{REPO}/configs/encoders/galah_leakfree.yaml')
    parser.add_argument('--resume-ckpt', default=os.environ.get('RESUME_CKPT', ''))
    cli = parser.parse_args()
    args_dir = cli.config

    if not os.path.exists(args_dir):
         # Create a default if None is specified
         print(f"Missing {args_dir}, please create it before running.")
         exit(1)

    data_args = Container(**load_yaml(args_dir)['Data'])
    data_args.resume_ckpt = ''

    if cli.resume_ckpt and os.path.exists(cli.resume_ckpt):
        # Spot-requeue warm resume: keep writing into the interrupted run's dir
        # and warm-start from its best checkpoint (optimizer state restarts fresh).
        data_args.resume_ckpt = cli.resume_ckpt
        data_args.log_dir = os.path.dirname(cli.resume_ckpt)
        print(f"[resume] warm-start from {cli.resume_ckpt}; log_dir={data_args.log_dir}")
    elif data_args.load_checkpoint and hasattr(data_args, 'checkpoint_path') and data_args.checkpoint_path:
        checkpoint_dir = os.path.dirname(data_args.checkpoint_path)
        data_args.log_dir = checkpoint_dir
    else:
        current_date = datetime.date.today().strftime("%Y-%m-%d-%H-%M")
        os.makedirs(f"{data_args.log_dir}", exist_ok=True)
        os.makedirs(f"{data_args.log_dir}/{current_date}", exist_ok=True)
        data_args.log_dir = f"{data_args.log_dir}/{current_date}"

    train_df, val_df, test_df = get_dfs(filter_df=False, n_samples=100 if data_args.smoke_test else None,
                                        labels=data_args.prediction_labels)
    
    galah_transforms = Compose([
        GeneralSpectrumPreprocessor(
            wavelength_sections=[(4713.8, 4903.0), (5648.0, 5873.0), (6478.0, 6739.0), (7585.0, 7887.0)],
            resample_step=1.55e-5,
            median_filter_size=3,
            rv_norm=False,
            resample=False,
            continuum_norm=False,
            plot_steps=False,
            pad_gaps=True,
            full_wavelength_range=(4713.8, 7887.0),
            fill_value=0.0
        ),
        ToTensor()
    ])

    train_dataset = get_dataset(train_df, galah_transforms, data_args)
    val_dataset = get_dataset(val_df, galah_transforms, data_args)
    test_dataset = get_dataset(test_df, galah_transforms, data_args)

    if local_rank == 0:
        test_dataset_samples(train_dataset, num_iters=2)

    num_workers = infer_num_workers()

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=local_rank)
    train_dataloader = DataLoader(train_dataset,
                                batch_size=int(data_args.batch_size), 
                                num_workers=num_workers,
                                collate_fn=collate_with_idx,
                                sampler=train_sampler,
                                drop_last=True)

    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=local_rank)
    val_dataloader = DataLoader(val_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_with_idx,
                                sampler=val_sampler, 
                                num_workers=num_workers,
                                drop_last=True)

    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, num_replicas=world_size, rank=local_rank)
    test_dataloader = DataLoader(test_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_with_idx,
                                sampler=test_sampler, 
                                num_workers=num_workers,
                                drop_last=True)

    print("datasets sizes: ", len(train_dataset), len(val_dataset), len(test_dataset))
    
    model, model_args_dict = get_model(data_args, args_dir)
    model = model.to(local_rank)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters galah model: {num_params}")

    optim_args = Container(**load_yaml(args_dir)['Optimization'])
    loss_fn = CQR(quantiles=optim_args.quantiles, reduction='none')
    ssl_loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(optim_args.max_lr), weight_decay=float(optim_args.weight_decay))

    trainer = MaskedRegressorTrainer(model=model, optimizer=optimizer,
                            criterion=loss_fn, ssl_criterion=ssl_loss_fn,
                            output_dim=len(data_args.prediction_labels), scaler=None,
                        scheduler=None, train_dataloader=train_dataloader,
                        val_dataloader=val_dataloader, device=local_rank, num_quantiles=len(optim_args.quantiles),
                            log_path=data_args.log_dir, range_update=None,
                                    accumulation_step=1, max_iter=float(os.environ.get('MAX_ITER', 'inf')), w_name='snr',   # MAX_ITER = smoke cap, batches per epoch
                                    ssl_weight=float(getattr(data_args, 'ssl_weight', 0.5)),   # 1.0 = SSL only (no label loss)
                                    meta_names=data_args.meta_labels, use_meta=data_args.use_meta,
                                    # Opt-in: drop gap/pad pixels from the reconstruction loss.
                                    # GALAH pads with pad_gaps=True/fill_value=0 over the full
                                    # 4713.8-7887 A grid, so ~70% of the target is zeros.
                                    ssl_ignore_zeros=getattr(data_args, 'ssl_ignore_zeros', False),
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
        if local_rank == 0:
            output_filename = f'{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_results.json'
            with open(output_filename, "w") as f:
                json.dump(fit_res, f, indent=2)
            fig, axes = plot_fit(fit_res, legend='galah', train_test_overlay=True)
            plt.savefig(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_fit.png")
            plt.clf()

    elif data_args.mode == 'postproccess':
        print(f"loading features and dataframe from {data_args.postprocess_dir}...")
        data_args.log_dir = data_args.postprocess_dir
        features_test = np.load(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy")
        df = pd.read_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")

    else:
        if hasattr(data_args, 'isotropy_max_iter'):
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
                                                id_name='sobject_id')
            df.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv", index=False)

            df_val = save_predictions_to_dataframe(preds_val, targets_val, info_val,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                id_name='sobject_id')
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
            # Derive the plotted properties from the config instead of a hardcoded
            # 4-label list, so an abundance-supervised model (15 labels) gets one
            # pred-vs-true figure per label. Identical to the old behaviour for the
            # original TEFF/LOGG/FEH/VSINI config. NOTE: GALAH's SNR column is the
            # lowercase synthesized 'snr' (mean of snr_px_ccd1..4, galah.py:107).
            plot_cols = list(data_args.prediction_labels) + ['snr']
            postprocess_spectra(df, features_test, plot_cols, color_col='snr', snr_col='snr',
                                save_dir=f'{data_args.log_dir}/figs_{data_args.model_name}')

            xs, ys, wvs, info, loss = trainer.generate_samples(test_dataloader, device=local_rank, num_samples=10)
            print("shapes (xs, ys, wvs, loss): ", xs.shape, ys.shape, wvs.shape, loss.shape)
            plot_reconstruction(xs, ys, info, loss, wv=wvs, num_sampels=10, id_name='sobject_id', savedir=f'{data_args.log_dir}/figs_{data_args.model_name}')

            # Run analysis
            print("\n" + "="*80)
            print("RUNNING AUTOMATED ANALYSIS")
            print("="*80)

            analysis_dir = f'{data_args.log_dir}/analysis'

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
                    params=['snr'] + list(data_args.prediction_labels)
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
