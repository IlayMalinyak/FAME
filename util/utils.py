from __future__ import annotations
import torch
from torch import distributed as dist
from matplotlib import pyplot as plt
import numpy as np
import itertools
import os
import pandas as pd
import re
import random
from typing import List
import datetime
from typing import Dict, Tuple, Any, Optional
import logging
import sys, socket, pathlib


def convert_to_list(string_list:str):
    """
    Convert a string representation of a list to a list.

    Args:
        string_list (str): The string representation of the list.

    Returns:
        List: The list.
    """
    # Extract content within square brackets
    matches = re.findall(r'\[(.*?)\]', string_list)
    if matches:
        # Split by comma, remove extra characters except period, hyphen, underscore, and comma, and strip single quotes
        cleaned_list = [re.sub(r'[^A-Za-z0-9\-/_,.]', '', s) for s in matches[0].split(',')]
        return cleaned_list
    else:
        return []

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if using multiple GPUs
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def is_dist():
    return dist.is_available() and dist.is_initialized()

def get_rank():
    return dist.get_rank() if is_dist() else 0

def rank0_only_log(*a, **k):
    if get_rank() == 0:
        print(*a, **k)

def infer_num_workers(default=1):
    # SLURM_CPUS_PER_TASK is per TASK, and these jobs run --ntasks-per-node=1
    # while torchrun spawns one process PER GPU. Every local rank reads the same
    # env var, so returning cpt//2 gave (ranks * cpt/2) worker processes on cpt
    # cores: 2x oversubscribed at 4 GPUs/node (32 CPUs), 4x at 8 GPUs/node (64
    # CPUs). That thrashes the CPUs and starves the GPUs — measured as aggregate
    # throughput FALLING from 1008 to 876 samples/s when going 4 -> 16 GPUs.
    # Divide by the local rank count first.
    local = 1
    for var in ("LOCAL_WORLD_SIZE", "SLURM_GPUS_ON_NODE"):
        v = os.environ.get(var)
        if v:
            try:
                local = max(1, int(v))
                break
            except ValueError:
                pass

    cpt = os.environ.get("SLURM_CPUS_PER_TASK")
    if cpt:
        # -1 leaves a core per rank for the main process / NCCL progress thread
        return max(1, int(cpt) // local - 1)

    cpg = os.environ.get("SLURM_CPUS_PER_GPU")
    if cpg:
        # already per-GPU, so no division by local rank count
        return max(1, int(cpg) // 2)

    # Robust fallback: CPUs actually available to this process (honors cgroups)
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = multiprocessing.cpu_count()

    return max(1, n // 2)

def setup(backend=None):
    """
    Setup the distributed training environment.

    Returns:
        local_rank (int): GPU id to use on this node
        world_size (int): total number of processes
        gpus_per_node (int): number of GPUs visible per node
    """
    if backend is None:
        backend = os.environ.get("DIST_BACKEND", "nccl")
    # Check if we're in a distributed environment
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        # Distributed training environment (torchrun/SLURM)
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = dist.get_world_size()
        gpus_per_node = torch.cuda.device_count()

        torch.cuda.set_device(local_rank)

        if dist.get_rank() == 0:
            print(f"[DDP] Initialized: world_size={world_size}, gpus_per_node={gpus_per_node}", flush=True)

        return local_rank, world_size, gpus_per_node
    else:
        # Single process training (regular python execution)
        local_rank = 0
        world_size = 1
        gpus_per_node = torch.cuda.device_count()
        
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        
        print(f"[Single GPU] Initialized: world_size={world_size}, gpus_per_node={gpus_per_node}", flush=True)
        
        return local_rank, world_size, gpus_per_node

def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()

class MinLevelFilter(logging.Filter):
    def __init__(self, min_level):
        super().__init__()
        self.min_level = min_level
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= self.min_level

def set_logger(data_args, redirect_prints=False):
    """
    Configure logging per-rank.
    Creates:
      <data_args.log_dir>/ranks/rankXXX.out  (INFO+)
      <data_args.log_dir>/ranks/rankXXX.err  (ERROR+)
    Streams to console only on rank 0.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    node = socket.gethostname()
    log_dir = pathlib.Path(data_args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # avoid duplicate handlers if re-called
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try: h.close()
        except Exception: pass

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [node:%(node)s rank:%(rank)03d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    # inject rank/node into records
    class CtxFilter(logging.Filter):
        def filter(self, record):
            record.rank = rank
            record.node = node
            return True
    logger.addFilter(CtxFilter())

    # file: INFO and above
    fh = logging.FileHandler(log_dir / f"rank{rank:03d}.out", mode="a")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # file: only ERROR and above
    eh = logging.FileHandler(log_dir / f"rank{rank:03d}.err", mode="a")
    eh.setLevel(logging.ERROR)
    eh.addFilter(MinLevelFilter(logging.ERROR))
    eh.setFormatter(fmt)
    logger.addHandler(eh)

    # console: only on rank 0
    if rank == 0:
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(logging.INFO)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    # route warnings to logging
    logging.captureWarnings(True)

    # capture uncaught exceptions into the error file
    def _excepthook(exc_type, exc, tb):
        logging.getLogger().exception("Uncaught exception", exc_info=(exc_type, exc, tb))
        # re-raise to let torchrun handle shutdown cleanly
        sys.__excepthook__(exc_type, exc, tb)
    sys.excepthook = _excepthook

    # optional: redirect plain prints on non-rank0 to the per-rank files
    if redirect_prints and rank != 0:
        sys.stdout = open(log_dir / f"rank{rank:03d}.out", "a", buffering=1)
        sys.stderr = open(log_dir / f"rank{rank:03d}.err", "a", buffering=1)

    return logger

import logging, sys, os, socket, pathlib
import torch.distributed as dist

def setup_rank_logging(data_args, redirect_prints=False):
    """Call immediately after dist.init_process_group()."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    node = socket.gethostname()
    job  = os.environ.get("SLURM_JOB_ID", "nojid")

    # 1) Inject fields into ALL LogRecords (prevents KeyError on %(node)s)
    orig_factory = logging.getLogRecordFactory()
    def record_factory(*args, **kwargs):
        record = orig_factory(*args, **kwargs)
        # ensure attributes exist on every record
        if not hasattr(record, "rank"): record.rank = rank
        if not hasattr(record, "node"): record.node = node
        if not hasattr(record, "job"):  record.job  = job
        return record
    logging.setLogRecordFactory(record_factory)

    # 2) Clean root logger, set level
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try: h.close()
        except Exception: pass

    # 3) Paths
    log_dir = pathlib.Path(data_args.log_dir) / f"job{job}_ranks"
    log_dir.mkdir(parents=True, exist_ok=True)

    # 4) Formatters (use %-style; fields guaranteed by record_factory)
    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [node:%(node)s rank:%(rank)03d job:%(job)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 5) Handlers
    from logging.handlers import RotatingFileHandler
    fh = RotatingFileHandler(log_dir / f"rank{rank:03d}.out", maxBytes=10_000_000, backupCount=3)
    fh.setLevel(logging.INFO);  fh.setFormatter(fmt); logger.addHandler(fh)

    eh = RotatingFileHandler(log_dir / f"rank{rank:03d}.err", maxBytes=10_000_000, backupCount=3)
    eh.setLevel(logging.ERROR); eh.setFormatter(fmt); logger.addHandler(eh)

    if rank == 0:
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(logging.INFO); sh.setFormatter(fmt); logger.addHandler(sh)

    # 6) Optionally capture warnings & redirect prints
    logging.captureWarnings(True)
    if redirect_prints and rank != 0:
        sys.stdout = open(log_dir / f"rank{rank:03d}.out", "a", buffering=1)
        sys.stderr = open(log_dir / f"rank{rank:03d}.err", "a", buffering=1)

    return logger


# def setup():
#     """
#     Setup the distributed training environment.
#     """
#     try:
#         world_size    = int(os.environ["WORLD_SIZE"])
#     except KeyError:
#         world_size = int(os.environ['SLURM_NTASKS'])
#     rank          = int(os.environ["SLURM_PROCID"])
#     jobid         = int(os.environ["SLURM_JOBID"])
#     gpus_per_node = torch.cuda.device_count()
#     print('jobid ', jobid)
#     print('gpus per node ', gpus_per_node)
#     print(f"Hello from rank {rank} of {world_size} where there are" \
#           f" {gpus_per_node} allocated GPUs per node. ", flush=True)

#     # initialize the process group
#     dist.init_process_group("nccl", rank=rank, world_size=world_size)
    
#     if rank == 0: print(f"Group initialized? {dist.is_initialized()}", flush=True)
#     local_rank = rank - gpus_per_node * (rank // gpus_per_node)
#     torch.cuda.set_device(local_rank)
#     print(f"rank: {rank}, local_rank: {local_rank}")
#     return local_rank, world_size, gpus_per_node

class Container(object):
  '''A container class that can be used to store any attributes.'''
  def __init__(self, **kwargs):
    self.__dict__.update(kwargs)
  
  def load_dict(self, dict):
    for key, value in dict.items():
      if getattr(self, key, None) is None:
        setattr(self, key, value)

  def print_attributes(self):
    for key, value in vars(self).items():
      print(f"{key}: {value}")

  def get_dict(self):
    return self.__dict__

def plot_fit(
    fit_res: dict,
    fig: plt.figure = None,
    log_loss: bool = False,
    legend: bool = None,
    train_test_overlay: bool = False,
):
    """
    Plot fit results.

    Args:
        fit_res (dict): The fit results.
        fig (plt.figure, optional): The figure to plot on. Defaults to None.
        log_loss (bool, optional): Whether to plot the loss on a log scale. Defaults to False.
        legend (bool, optional): The legend to use. Defaults to None.
        train_test_overlay (bool, optional): Whether to overlay the train and test results. Defaults to False.

    Returns:
        Tuple[plt.figure, plt.axes]: The figure and axes.
    """
    if fig is None:
        nrows = 1 if train_test_overlay else 2
        ncols = 1 if np.isnan(fit_res['train_acc']).any() else 2
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=(12 * ncols, 8 * nrows),
            sharex="col",
            sharey=False,
            squeeze=False,
        )
        axes = axes.reshape(-1)
    else:
        axes = fig.axes

    for ax in axes:
        for line in ax.lines:
            if line.get_label() == legend:
                line.remove()
    if ncols > 1:
        p = itertools.product(enumerate(["train", "val"]), enumerate(["loss", "acc"]))
    else:
        p = itertools.product(enumerate(["train", "val"]), enumerate(["loss"]))
    for (i, traintest), (j, lossacc) in p:
        ax = axes[j if train_test_overlay else i * 2 + j]

        attr = f"{traintest}_{lossacc}"
        data =fit_res[attr]
        label = traintest if train_test_overlay else legend
        h = ax.plot(np.arange(1, len(data) + 1), data, label=label)
        ax.set_title(attr)

        if lossacc == "loss":
            ax.set_xlabel("Iteration #")
            ax.set_ylabel("Loss")
            if log_loss:
                ax.set_yscale("log")
                ax.set_ylabel("Loss (log)")
        else:
            ax.set_xlabel("Epoch #")
            ax.set_ylabel("Accuracy (%)")

        if legend or train_test_overlay:
            ax.legend()
        ax.grid(True)

    return fig, axes


def plot_lr_schedule(scheduler, steps_per_epoch, epochs):
    """
    Plot the learning rate schedule.
    
    Args:
    scheduler: The OneCycleLR scheduler.
    steps_per_epoch: The number of steps (batches) per epoch.
    epochs: The total number of epochs.
    """
    lrs = []
    total_steps = steps_per_epoch * epochs
    for _ in range(total_steps):
        lrs.append(scheduler.get_last_lr()[0])
        scheduler.optimizer.step()
        scheduler.step()
    fig, ax = plt.subplots(figsize=(28, 15))
    plt.plot(lrs)
    plt.title("Learning Rate Schedule")
    plt.xlabel("Step")
    plt.ylabel("Learning Rate")
    plt.xticks(
         rotation=90
    )
    plt.grid(True)
    return fig, ax

def create_kepler_df(kepler_path:str, table_path:str=None):
    """
    Create a DataFrame of Kepler data files.

    Args:
        kepler_path (str): The path to the Kepler data files.
        table_path (str, optional): The path to the table of Kepler data. Defaults to None.
    Returns:
        pd.DataFrame: The DataFrame of Kepler data files.
    """

    data_files_info = []
    for file in os.listdir(kepler_path):
        obj_id = extract_object_id(file)
        if obj_id:
            data_files_info.append({'KID': obj_id, 'data_file_path':os.path.join(kepler_path, file) })
    if len(data_files_info) == 0:
        print("no files found in ", kepler_path)
        return pd.DataFrame({'KID':[], 'data_file_path':'[]'})
    kepler_df = pd.DataFrame(data_files_info)
    kepler_df['KID'] = kepler_df['KID'].astype('int64')
    kepler_df['data_file_path'] = kepler_df['data_file_path'].astype('string')

    if table_path is None:
        return kepler_df
    table_df = pd.read_csv(table_path)
    final_df = table_df.merge(kepler_df, on='KID', how='inner', sort=False)
    return final_df

def kepler_collate_fn(batch:List):
    """
    Collate function for the Kepler dataset.        
    """
    # Separate the elements of each sample tuple (x, y, mask, info) into separate lists
    x1, x2, y, x1_target, x2_target, infos = zip(*batch)

    # Convert lists to tensors
    x1_tensor = torch.stack(x1, dim=0)
    x2_tensor = torch.stack(x2, dim=0)
    x1_target_tensor = torch.stack(x1_target, dim=0)
    x2_target_tensor = torch.stack(x2_target, dim=0)

    # Handle targets - check if they're dictionaries (neighbor pairs)
    if isinstance(y[0], dict) and 'anchor' in y[0]:
        # Stack dict values separately for neighbor pairs
        y_tensor = {}
        for key in y[0].keys():
            y_tensor[key] = torch.stack([sample[key] for sample in y], dim=0)
    else:
        # Regular tensor stacking for normal datasets
        y_tensor = torch.stack(y, dim=0)

    return x1_tensor, x2_tensor, y_tensor, x1_target_tensor, x2_target_tensor, infos


def collate_with_idx(batch):
    # drop skipped items
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None  # DataLoader will hand this to the loop; you can skip the step

    data, idxs = zip(*batch)
    # use your original collate for tensors
    out = kepler_collate_fn(data)  # or collate_triplets(data)
    # attach indices for debugging
    return out, torch.as_tensor(idxs, dtype=torch.long)

def multi_quarter_kepler_df(root_kepler_path:str, Qs:List, table_path:str=None):
    """
    Create a DataFrame of multi-quarter Kepler data files.

    Args:
        root_kepler_path (str): The root path to the Kepler data files.
        Qs (List): The list of quarters to include.
        table_path (str, optional): The path to the table of Kepler data. Defaults to None.
    Returns:
        pd.DataFrame: The DataFrame of multi-quarter Kepler data files.
    """
    
    print("creating multi quarter kepler df with Qs ", Qs, "table path " , table_path)
    dfs = []
    for q in Qs:
        kepler_path = os.path.join(root_kepler_path, f"Q{q}")
        print("kepler path ", kepler_path)
        df = create_kepler_df(kepler_path, table_path)
        print("length of df ", len(df))
        dfs.append(df)
    if 'Prot' in dfs[0].columns:
        if 'Prot_err' in dfs[0].columns:
            merged_df = pd.concat(dfs).groupby('KID').agg({'Prot': 'first', 'Prot_err': 'first', 'Teff': 'first',
            'logg': 'first', 'data_file_path': list}).reset_index()
        else:
            merged_df = pd.concat(dfs).groupby('KID').agg({'Prot': 'first', 'data_file_path': list}).reset_index()
    elif 'i' in dfs[0].columns:
        merged_df = pd.concat(dfs).groupby('KID').agg({'i': 'first', 'data_file_path': list}).reset_index()
    else:
        merged_df = pd.concat(dfs).groupby('KID')['data_file_path'].apply(list).reset_index()
    merged_df['number_of_quarters'] = merged_df['data_file_path'].apply(lambda x: len(x))
    return merged_df

def extract_object_id(file_name:str):
    """
    Extract the object ID from a file name.

    Args:
        file_name (str): The file name.

    Returns:
        str: The object ID.
    """
    match = re.search(r'kplr(\d{9})-\d{13}_llc.fits', file_name)
    return match.group(1) if match else None


def convert_to_list(string_list:str):
    """
    Convert a string representation of a list to a list.

    Args:
        string_list (str): The string representation of the list.

    Returns:
        List: The list.
    """
    # Extract content within square brackets
    matches = re.findall(r'\[(.*?)\]', string_list)
    if matches:
        # Split by comma, remove extra characters except period, hyphen, underscore, and comma, and strip single quotes
        cleaned_list = [re.sub(r'[^A-Za-z0-9\-/_,.]', '', s) for s in matches[0].split(',')]
        return cleaned_list
    else:
        return []

def convert_to_tuple(string:str):
    """
    Convert a string representation of a tuple to a tuple.

    Args:
        string (str): The string representation of the tuple.

    Returns:
        Tuple: The tuple.
    """
    values = string.strip('()').split(',')
    return tuple(int(value) for value in values)

def convert_ints_to_list(string:str):
    """
    Convert a string representation of a list of integers to a list of integers.

    Args:
        string (str): The string representation of the list of integers.

    Returns:
        List: The list of integers.
    """
    values = string.strip('()').split(',')
    return [int(value) for value in values]

def convert_floats_to_list(string:str):
    """
    Convert a string representation of a list of floats to a list of floats.

    Args:
        string (str): The string representation of the list of floats.
    Returns:
        List: The list of floats.
    """
    string = string.replace(' ', ',')
    string = string.replace('[', '')
    string = string.replace(']', '')
    numbers = string.split(',')    
    return [float(num) for num in numbers if len(num)]

def extract_qs(path:str):
    """
    Extract the quarters numbers from a string.

    Args:
        path (str): The string containing the quarter numbers.

    Returns:
        List: The list of quarter numbers.
    """
    qs_numbers = []
    for p in path:
        match = re.search(r'[\\/]Q(\d+)[\\/]', p)
        if match:
            qs_numbers.append(int(match.group(1)))
    return qs_numbers

def consecutive_qs(qs_list:List[int]):
    """
    calculate the length of the longest consecutive sequence of 'qs'
    Args:
        qs_list (List[int]): The list of quarter numbers.
    Returns:
        int: The length of the longest consecutive sequence of 'qs'.
    """

    max_length = 0
    current_length = 1
    for i in range(1, len(qs_list)):
        if qs_list[i] == qs_list[i-1] + 1:
            current_length += 1
        else:
            max_length = max(max_length, current_length)
            current_length = 1
    return max(max_length, current_length)

def find_longest_consecutive_indices(nums:List[int]):
    """
    Find the indices of the longest consecutive sequence of numbers.
    Args:
        nums (List[int]): The list of numbers.
    Returns:
        Tuple[int, int]: The start and end indices of the longest consecutive sequence.
    """
    start, end = 0, 0
    longest_start, longest_end = 0, 0
    max_length = 0

    for i in range(1, len(nums)):
        if nums[i] == nums[i-1] + 1:
            end = i
        else:
            start = i

        if end - start > max_length:
            max_length = end - start
            longest_start = start
            longest_end = end

    return longest_start, longest_end

def get_all_samples_df(num_qs:int=8, read_from_csv:bool=True):
    """
    Get all samples DataFrame.
    Args:
        num_qs (int, optional): The minimum number of quarters. Defaults to 8.
    Returns:
        pd.DataFrame: The DataFrame of all samples.
    """
    if read_from_csv:
        kepler_df = pd.read_csv('/data/lightPred/tables/all_kepler_samples.csv')
    else:
        kepler_df = multi_quarter_kepler_df('/data/lightPred/data/', table_path=None, Qs=np.arange(3,17))
    try:
        kepler_df['data_file_path'] = kepler_df['data_file_path'].apply(convert_to_list)
    except TypeError:
        pass
    kepler_df['qs'] = kepler_df['data_file_path'].apply(extract_qs)  # Extract 'qs' numbers
    kepler_df['num_qs'] = kepler_df['qs'].apply(len)  # Calculate number of quarters
    kepler_df['consecutive_qs'] = kepler_df['qs'].apply(consecutive_qs)  # Calculate length of longest consecutive sequence
    if num_qs is not None:
        # kepler_df = kepler_df[kepler_df['num_qs'] >= num_qs]
        kepler_df = kepler_df[kepler_df['consecutive_qs'] >= num_qs]
        kepler_df['longest_consecutive_qs_indices'] = kepler_df['longest_consecutive_qs_indices'].apply(convert_ints_to_list)
    return kepler_df

def giant_cond(x):
    """
    condition for red giants in kepler object.
    the criterion for red giant is given in Ciardi et al. 2011
    :param: x row in dataframe with columns - Teff, logg
    :return: boolean
    """
    logg, teff = x['logg'], x['Teff']
    if teff >= 6000:
        thresh = 3.5
    elif teff <= 4250:
        thresh = 4
    else:
        thresh = 5.2 - (2.8 * 1e-4 * teff)
    return logg >= thresh

def norm_col(df, col):
    """
    Normalize a column in a DataFrame.

    Args:
        df (pd.DataFrame): The DataFrame.
        col (str): The column to normalize.

    Returns:
        pd.DataFrame: The normalized DataFrame.
    """
    df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())
    return df

def extract_date(p):
    match = re.search(r'\d{4}-\d{2}-\d{2}', p)
    if match:
        date = match.group(0)
        print(f"Extracted date: {date}")
    else:
        print("No date found in the path.")


def save_predictions_to_dataframe(preds, targets, info, prediction_labels, quantiles,
                                cls_labels=[], preds_cls=None, cls_idx=0, id_name='obsid', info_keys=[],
                                save_path=None, verbose=True):
    """
    Save model predictions, including quantile predictions, to a DataFrame and optionally to CSV.
    
    Args:
        preds (np.ndarray): Predictions array of shape (batch_size, n_labels, n_quantiles)
        targets (np.ndarray): Target values array of shape (batch_size, n_labels)
        info (dict): Dictionary containing additional information about the predictions
        prediction_labels (list): List of label names
        quantiles (list): List of quantile values used in prediction
        save_path (str, optional): Path to save CSV file. If None, only returns DataFrame
        verbose (bool): Whether to print shape information
    
    Returns:
        pd.DataFrame: DataFrame containing predictions and targets
    
    Raises:
        ValueError: If input shapes are inconsistent
    """
    batch_size = preds.shape[0]
    df_dict = {
        # Add target values - use numpy array indexing
        **{f'target_{label}': targets[:, i] for i, label in enumerate(prediction_labels)},
        # Add predictions for each quantile - use numpy array indexing
        **{
            f'pred_{label}_q{quantile:.3f}': preds[:, i, q_idx]
            for i, label in enumerate(prediction_labels)
            for q_idx, quantile in enumerate(quantiles)
        },
        **{f'target_{label}': targets[:, cls_idx+i] for i, label in enumerate(cls_labels)},
        **{
            f'pred_{label}': preds_cls[:, i]
            for i, label in enumerate(cls_labels)
        },

    }


    def _normalize_column(key, value):
        """Ensure info columns align with the batch length, padding if needed."""
        if isinstance(value, pd.Series):
            column = value.to_numpy()
        elif isinstance(value, np.ndarray):
            column = value
        elif isinstance(value, (list, tuple)):
            column = np.asarray(value)
        else:
            column = np.full(batch_size, value)

        column = np.asarray(column)
        if column.ndim == 0:
            column = np.full(batch_size, column.item())
        else:
            column = np.ravel(column)

        length = column.shape[0]
        if length > batch_size:
            raise ValueError(
                f"info['{key}'] has length {length}, expected at most {batch_size} to match predictions."
            )

        if length < batch_size:
            pad_length = batch_size - length
            if np.issubdtype(column.dtype, np.number):
                column = column.astype(float, copy=False)
                padding = np.full(pad_length, np.nan, dtype=column.dtype)
            else:
                column = column.astype(object)
                padding = np.full(pad_length, np.nan, dtype=object)
            column = np.concatenate([column, padding])

        return column

    info_columns = info_keys if info_keys else info.keys()
    for key in info_columns:
        if key not in info:
            continue
        # Do not let info metadata clobber the model's own predictions/targets.
        # The activity_v2 proxy pipeline (merge_kepler_catalog) injects catalog
        # columns named pred_Prot_q0.100..0.900 (the input proxies); those land in
        # `info` and would otherwise overwrite the freshly-computed model preds of
        # the same name, silently saving the catalog proxy instead of the model.
        if key in df_dict:
            if verbose:
                print(f"Keeping model column '{key}'; skipping same-named info key.")
            continue
        try:
            df_dict[key] = _normalize_column(key, info[key])
        except (ValueError, TypeError) as e:
            if verbose:
                print(f"Skipping info key '{key}' due to error: {e}")
            continue

    df = pd.DataFrame(df_dict)

    # Save to CSV if path is provided
    if save_path is not None:
        df.to_csv(save_path, index=False)
        if verbose:
            print(f"Saved predictions to: {save_path}")
    
    return df



def predict_results(trainer, val_dataloader, test_dataloader, loss_fn, labels,
                     data_args, optim_args, model_name, exp_num,
                      datetime_dir, local_rank, world_size, info_keys=['Prot_ref']):
    preds_val, targets_val, info = trainer.predict(val_dataloader, device=local_rank)

    preds, targets, info = trainer.predict(test_dataloader, device=local_rank)

    print(info.keys())

    low_q = preds[:, :, 0] 
    high_q = preds[:, :, -1]
    coverage = np.mean((targets >= low_q) & (targets <= high_q))
    print('coverage: ', coverage)

    cqr_errs = loss_fn.calibrate(preds_val, targets_val)
    print(targets.shape, preds.shape)
    preds_cqr = loss_fn.predict(preds, cqr_errs)

    low_q = preds_cqr[:, :, 0]
    high_q = preds_cqr[:, :, -1]
    coverage = np.mean((targets >= low_q) & (targets <= high_q))
    print('coverage after calibration: ', coverage)

    df = save_predictions_to_dataframe(preds, targets, info, labels, optim_args.quantiles,
    id_name='KID', info_keys=info_keys)

    df.to_csv(f"{data_args.log_dir}/{datetime_dir}/{model_name}_{exp_num}.csv", index=False)
    print('predictions saved in', f"{data_args.log_dir}/{datetime_dir}/{model_name}_{exp_num}.csv")

    df_cqr = save_predictions_to_dataframe(preds_cqr, targets, info, labels, optim_args.quantiles,
    id_name='KID', info_keys=info_keys)

    df_cqr.to_csv(f"{data_args.log_dir}/{datetime_dir}/{model_name}_{exp_num}_cqr.csv", index=False)
    print('predictions saved in', f"{data_args.log_dir}/{datetime_dir}/{model_name}_{exp_num}_cqr.csv")



def distributed_predict(trainer, dataset, batch_size, device,
                        collate_fn=None, num_workers=4):
    """
    Run model inference distributed across all GPUs, then aggregate.
    Returns (preds, targets, features, info, loss) on rank 0, None on others.
    Uses sequential partitioning so concatenation preserves original dataset order.
    """
    from torch.utils.data import DataLoader, Subset

    if not is_dist():
        # Single-GPU fallback
        dl = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        drop_last=False, collate_fn=collate_fn,
                        num_workers=num_workers,
                        prefetch_factor=2 if num_workers > 0 else None)
        return trainer.predict(dl, device=device)

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    n = len(dataset)

    # Sequential partitioning: rank i gets [start_i, end_i)
    chunk = n // world_size
    remainder = n % world_size
    # First `remainder` ranks get one extra sample
    if rank < remainder:
        start = rank * (chunk + 1)
        end = start + chunk + 1
    else:
        start = remainder * (chunk + 1) + (rank - remainder) * chunk
        end = start + chunk

    indices = list(range(start, end))
    subset = Subset(dataset, indices)
    dl = DataLoader(subset, batch_size=batch_size, shuffle=False,
                    drop_last=False, collate_fn=collate_fn,
                    num_workers=num_workers,
                    prefetch_factor=2 if num_workers > 0 else None)

    preds, targets, features, info, loss = trainer.predict(dl, device=device)

    # --- Gather numpy arrays via all_gather ---
    def _gather_array(arr):
        """Gather a numpy array from all ranks, return concatenated on rank 0."""
        t = torch.from_numpy(arr).to(device)
        # Communicate local sizes (first dim may differ across ranks)
        local_n = torch.tensor([t.shape[0]], dtype=torch.long, device=device)
        all_n = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world_size)]
        dist.all_gather(all_n, local_n)

        # Build receive buffers with correct shapes
        other_dims = t.shape[1:]
        gathered = [torch.zeros(int(all_n[r].item()), *other_dims,
                                dtype=t.dtype, device=device)
                    for r in range(world_size)]
        dist.all_gather(gathered, t)

        if rank == 0:
            return torch.cat(gathered, dim=0).cpu().numpy()
        return None

    agg_preds = _gather_array(preds)
    agg_targets = _gather_array(targets)
    agg_features = _gather_array(features)

    # --- Gather info dicts via all_gather_object ---
    all_infos = [None] * world_size
    dist.all_gather_object(all_infos, info)

    agg_info = None
    if rank == 0:
        agg_info = {}
        for d in all_infos:
            for key, val in d.items():
                if key not in agg_info:
                    agg_info[key] = []
                if isinstance(val, (list, tuple)):
                    agg_info[key].extend(val)
                elif isinstance(val, np.ndarray):
                    agg_info[key].append(val)
                else:
                    agg_info[key].append(val)
        # Concatenate any numpy arrays that were collected
        for key in agg_info:
            if len(agg_info[key]) > 0 and isinstance(agg_info[key][0], np.ndarray):
                agg_info[key] = np.concatenate(agg_info[key], axis=0)

    # --- Gather loss and compute mean across ranks ---
    loss_tensor = torch.tensor([loss], dtype=torch.float64, device=device)
    dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
    agg_loss = loss_tensor.item() / world_size

    if rank == 0:
        return agg_preds, agg_targets, agg_features, agg_info, agg_loss
    return None


def aggregate_predictions(
    preds_val: np.ndarray, 
    targets_val: np.ndarray, 
    features_val: np.ndarray, 
    info: Dict[str, Any],
    device: Optional[torch.device] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Aggregate predictions across all ranks in distributed training.
    
    Args:
        preds_val: Predictions array of shape (n_samples, h_pred)
        targets_val: Targets array of shape (n_samples, h_target) 
        features_val: Features array of shape (n_samples, h_feat)
        info: Dictionary containing metadata
        device: Device to use for operations (optional)
        
    Returns:
        Tuple of (aggregated_preds, aggregated_targets, aggregated_features, aggregated_info)
    """
    if not dist.is_initialized():
        # If not using distributed training, return as-is
        return preds_val, targets_val, features_val, info
    
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Convert numpy arrays to tensors
    preds_tensor = torch.from_numpy(preds_val).to(device)
    targets_tensor = torch.from_numpy(targets_val).to(device)
    features_tensor = torch.from_numpy(features_val).to(device)

    # Preserve full trailing shape so 3-D preds (N, n_targets, n_quantiles)
    # don't get silently flattened by the gather buffer.
    preds_trail    = tuple(preds_tensor.shape[1:])    or (1,)
    targets_trail  = tuple(targets_tensor.shape[1:])  or (1,)
    features_trail = tuple(features_tensor.shape[1:]) or (0,)

    # Gather batch sizes from all ranks (trailing dims assumed uniform across
    # ranks since they all run the same model on the same dataset shape).
    local_batch = torch.tensor([preds_tensor.shape[0]], dtype=torch.long, device=device)
    all_batches = [torch.zeros_like(local_batch) for _ in range(world_size)]
    dist.all_gather(all_batches, local_batch)
    batches = [int(b.item()) for b in all_batches]
    total_samples = sum(batches)
    local_shapes = local_batch  # kept for downstream `local_shapes[0].item()` reference

    # Gather predictions (3-D safe)
    preds_list = [torch.zeros((b,) + preds_trail,
                              dtype=preds_tensor.dtype, device=device)
                  for b in batches]
    dist.all_gather(preds_list, preds_tensor)
    aggregated_preds = torch.cat(preds_list, dim=0)

    # Gather targets
    targets_list = [torch.zeros((b,) + targets_trail,
                                dtype=targets_tensor.dtype, device=device)
                    for b in batches]
    dist.all_gather(targets_list, targets_tensor)
    aggregated_targets = torch.cat(targets_list, dim=0)

    # Gather features
    features_list = [torch.zeros((b,) + features_trail,
                                 dtype=features_tensor.dtype, device=device)
                     for b in batches]
    dist.all_gather(features_list, features_tensor)
    aggregated_features = torch.cat(features_list, dim=0)
    
    # Convert back to numpy (only on rank 0 to save memory)
    if rank == 0:
        agg_preds_np = aggregated_preds.cpu().numpy()
        agg_targets_np = aggregated_targets.cpu().numpy()
        agg_features_np = aggregated_features.cpu().numpy()
    else:
        # Return empty arrays for non-master ranks if desired
        agg_preds_np = np.array([])
        agg_targets_np = np.array([])
        agg_features_np = np.array([])
    
    # Aggregate info dictionary
    aggregated_info = {}
    
    # Get all keys from rank 0 to ensure consistency
    if rank == 0:
        keys = list(info.keys())
    else:
        keys = None
    
    # Broadcast keys from rank 0
    keys = [keys] # Wrap in list to use all_gather_object
    dist.broadcast_object_list(keys, src=0)
    keys = keys[0]
    
    local_n = int(local_shapes[0].item())

    def _length_of(v):
        if isinstance(v, np.ndarray):
            return v.shape[0] if v.ndim > 0 else -1
        if isinstance(v, (list, tuple)):
            return len(v)
        return -1

    for key in keys:
        val = info.get(key, None)
        is_per_sample = _length_of(val) == local_n

        if is_per_sample:
            # Use all_gather_object: handles ndarrays, lists, and string-typed
            # per-sample info (KID, data_file_path, FITS metadata, etc.). Slower
            # than NCCL all_gather, but predicate/target/feature tensors above
            # already used NCCL, so this only runs on metadata.
            gathered = [None] * world_size
            try:
                dist.all_gather_object(gathered, val)
                if rank == 0:
                    if isinstance(val, np.ndarray):
                        # Mix of dtypes across ranks would crash concat; cast to object first if needed
                        try:
                            aggregated_info[key] = np.concatenate(gathered, axis=0)
                        except Exception:
                            merged = []
                            for g in gathered:
                                merged.extend(np.asarray(g).tolist())
                            aggregated_info[key] = np.asarray(merged, dtype=object)
                    else:
                        merged = []
                        for g in gathered:
                            merged.extend(g)
                        aggregated_info[key] = merged
                else:
                    aggregated_info[key] = np.array([]) if isinstance(val, np.ndarray) else []
            except Exception as e:
                if rank == 0:
                    print(f"Warning: Failed to aggregate {key}: {e}")
                    aggregated_info[key] = val
        else:
            # Scalars / global metadata: keep rank 0's value
            if rank == 0:
                aggregated_info[key] = val

    if rank == 0:
        aggregated_info['total_samples'] = {
            'predictions': total_samples,
            'targets': total_samples, 
            'features': total_samples
        }
        aggregated_info['world_size'] = world_size
    
    return agg_preds_np, agg_targets_np, agg_features_np, aggregated_info


def aggregate_predictions_all_ranks(
    preds_val: np.ndarray, 
    targets_val: np.ndarray, 
    features_val: np.ndarray, 
    info: Dict[str, Any],
    device: Optional[torch.device] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Alternative version that returns full arrays on all ranks.
    Use this if you need the aggregated results on all processes.
    """
    if not dist.is_initialized():
        return preds_val, targets_val, features_val, info
    
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Convert and gather (same as above)
    preds_tensor = torch.from_numpy(preds_val).to(device)
    targets_tensor = torch.from_numpy(targets_val).to(device)  
    features_tensor = torch.from_numpy(features_val).to(device)
    
    local_shapes = torch.tensor([
        preds_tensor.shape[0],
        preds_tensor.shape[1] if preds_tensor.dim() > 1 else 1,
        targets_tensor.shape[1] if targets_tensor.dim() > 1 else 1,
        features_tensor.shape[1] if features_tensor.dim() > 1 else 0
    ], dtype=torch.long, device=device)
    
    all_shapes = [torch.zeros_like(local_shapes) for _ in range(world_size)]
    dist.all_gather(all_shapes, local_shapes)

    global_pred_dim = max(shapes[1].item() for shapes in all_shapes)
    global_target_dim = max(shapes[2].item() for shapes in all_shapes)
    global_feature_dim = max(shapes[3].item() for shapes in all_shapes)
    
    # Resize empty local tensors if needed to match global dim
    if features_tensor.shape[1] != global_feature_dim and features_tensor.shape[0] == 0:
         features_tensor = torch.zeros((0, global_feature_dim), dtype=features_tensor.dtype, device=device)
    if preds_tensor.shape[1] != global_pred_dim and preds_tensor.shape[0] == 0:
        preds_tensor = torch.zeros((0, global_pred_dim), dtype=preds_tensor.dtype, device=device)   
    if targets_tensor.shape[1] != global_target_dim and targets_tensor.shape[0] == 0:
        targets_tensor = torch.zeros((0, global_target_dim), dtype=targets_tensor.dtype, device=device)
    
    # Gather all arrays
    preds_list = [torch.zeros(shapes[0].item(), global_pred_dim,
                             dtype=preds_tensor.dtype, device=device)
                  for shapes in all_shapes]
    dist.all_gather(preds_list, preds_tensor)
    
    targets_list = [torch.zeros(shapes[0].item(), global_target_dim,
                               dtype=targets_tensor.dtype, device=device)
                    for shapes in all_shapes]
    dist.all_gather(targets_list, targets_tensor)
    
    features_list = [torch.zeros(shapes[0].item(), global_feature_dim,
                                dtype=features_tensor.dtype, device=device)
                     for shapes in all_shapes]
    dist.all_gather(features_list, features_tensor)
    
    # Concatenate and convert to numpy on all ranks
    aggregated_preds = torch.cat(preds_list, dim=0).cpu().numpy()
    aggregated_targets = torch.cat(targets_list, dim=0).cpu().numpy()
    aggregated_features = torch.cat(features_list, dim=0).cpu().numpy()
    
    # Update info
    aggregated_info = info.copy()
    aggregated_info['total_samples'] = {
        'predictions': aggregated_preds.shape[0],
        'targets': aggregated_targets.shape[0],
        'features': aggregated_features.shape[0]
    }
    aggregated_info['world_size'] = world_size
    aggregated_info['rank'] = rank
    
    return aggregated_preds, aggregated_targets, aggregated_features, aggregated_info
