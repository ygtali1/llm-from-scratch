import torch
from torch.utils.data import Dataset

from torch.utils.data import Dataset, DataLoader


pad_id = 63

class TextDataset(Dataset):
    def __init__(self, token_ids: list, context_length: int, stride: int):
        super().__init__()
        self.inputs = []
        self.targets = []

        for i in range(0, len(token_ids) - context_length, stride):

            # 1) Slice (liste)
            input_chunk = token_ids[i : i + context_length]
            target_chunk = token_ids[i + 1 : i + context_length + 1]

            # 2) Truncate (liste)
            input_chunk = input_chunk[:context_length]
            target_chunk = target_chunk[:context_length]

            # 3) Padding (liste)
            if len(input_chunk) < context_length:
                input_chunk = input_chunk + [pad_id] * (context_length - len(input_chunk))

            if len(target_chunk) < context_length:
                target_chunk = target_chunk + [pad_id] * (context_length - len(target_chunk))

            # 4) Convert to tensor (EN SON!)
            input_tensor = torch.tensor(input_chunk, dtype=torch.long)
            target_tensor = torch.tensor(target_chunk, dtype=torch.long)

            self.inputs.append(input_tensor)
            self.targets.append(target_tensor)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


def create_data_loader(token_ids:list,context_lenght:int,stride:int,
                       batch_size:int,shuffle:bool=True,device:str="cpu"):

    dataset=TextDataset(token_ids,context_lenght,stride)
    dataloader=DataLoader(dataset,
                          batch_size=batch_size,
                          shuffle=shuffle,
                          generator=torch.Generator(device=device))

    return  dataloader




