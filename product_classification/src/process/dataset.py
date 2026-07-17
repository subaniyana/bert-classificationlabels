from datasets import load_from_disk
from transformers import DataCollatorWithPadding, AutoTokenizer
from torch.utils.data import DataLoader
from configuration.config import *

def get_dataset(ds_type='train'):
    path = PROCESSED_DATA_DIR / ds_type
    dataset = load_from_disk(path)
    return dataset



def get_dataloader(tokenizer,ds_type='train'):
    path=PROCESSED_DATA_DIR/ds_type
    dataset = load_from_disk(path)
    dataset.set_format(type='torch')
    #use DataCollatorWithPadding to pad the sequences to the same length
    collate_fn=DataCollatorWithPadding(tokenizer=tokenizer,padding=True,return_tensors='pt')
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE,shuffle=True,collate_fn=collate_fn)
    return dataloader
if __name__=='__main__':
    tokenizer=AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    train_dataloader=get_dataloader(tokenizer,ds_type='train')
    for batch in train_dataloader:
        for k,v in batch.items():
            print(k,v.shape)
        break


