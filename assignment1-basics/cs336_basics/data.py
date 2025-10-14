import torch
import numpy as np


def get_batch(dataset, batch_size, context_length, device):
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    # 计算最大起始索引（确保有足够的长度）
    max_start_idx = len(dataset) - context_length
    
    # 随机选择起始索引
    start_indices = np.random.randint(0, max_start_idx, size=batch_size)
    
    # 使用向量化操作提取输入和标签
    input_sequences = []
    label_sequences = []
    
    for start_idx in start_indices:
        # 输入：从start_idx到start_idx+context_length-1
        input_seq = dataset[start_idx:start_idx + context_length]
        # 标签：从start_idx+1到start_idx+context_length
        label_seq = dataset[start_idx + 1:start_idx + context_length + 1]
        
        input_sequences.append(input_seq)
        label_sequences.append(label_seq)
    
    # 转换为张量
    inputs = torch.tensor(np.array(input_sequences), dtype=torch.long)
    labels = torch.tensor(np.array(label_sequences), dtype=torch.long)
    
    # 移动到指定设备
    return inputs.to(device), labels.to(device)