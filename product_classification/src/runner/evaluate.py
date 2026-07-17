import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from configuration.config import *
from process.dataset import get_dataset
from runner.train import Trainer, TrainConfig


def evaluate():
    # 1  device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 2  tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)

    # 4  model
    # Auto default Binary Classification,use num_labels=n to multi-class
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR/'best_model'
    )
    #metrics function
    def compute_metrics(all_labels, all_preds)->dict:
        acc=accuracy_score(all_labels, all_preds)
        f1=f1_score(all_labels, all_preds, average='weighted')
        return {'accuracy': acc, 'f1': f1}

    train_config = TrainConfig()
    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer, padding=True, return_tensors='pt')
    train_dataset = get_dataset(ds_type='train').select(range(1000))  # 测试用
    test_dataset = get_dataset(ds_type='test').select(range(1000))  # select测试用
    trainer = Trainer(model=model,
                      train_dataset=train_dataset,
                      valid_dataset=test_dataset,
                      device=device,
                      collate_fn=collate_fn,
                      train_config=train_config,
                      compute_metrics=compute_metrics
                      )



    matrics=trainer.evaluate()
    print(matrics)

if __name__=='__main__':
    evaluate()