import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import time
from dataclasses import dataclass

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.cpu.amp import GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding

from configuration.config import *
from process.dataset import get_dataloader,get_dataset

#训练配置类
# class TrainConfig:
#     def __init__(self,epochs=10, batch_size=32, learning_rate=1e-5,output_dir='./models'):
#         self.epochs = epochs
#         self.batch_size = batch_size
#         self.learning_rate = learning_rate
#         self.output_dir = output_dir


#config class looks long, so use dataclass.
@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-5
    save_steps: int = 100
    early_stopping_metric: str = 'loss'#早停指标
    early_stopping_patience: int = 5#早停容忍度
    output_dir: str = './checkpoint'
    log_dir: str = './logs'
    use_amp:bool = True

class Trainer:
    def __init__(self, model, collate_fn,valid_dataset,compute_metrics, device,train_config,train_dataset=None):
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.compute_metrics = compute_metrics
        self.collate_fn = collate_fn
        self.device = device
        self.train_config = train_config
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.train_config.learning_rate)
        #全局迭代次数steps数
        self.step=1
        #tensorboard写入器
        self.writer = SummaryWriter(log_dir=str(Path(self.train_config.log_dir)/time.strftime("%Y-%m-%d-%H-%M-%S")))
        #全局最佳评估得分
        self.early_stopping_score = -float('inf')
        #容忍的计算器
        self.tolerance_counter = 0
        self.scaler=torch.GradScaler(device=self.device.type,enabled=self.train_config.use_amp)
        #检查点文件路径
        self.checkpoint_path=Path(self.train_config.output_dir)/'last'/'checkpoint.pt'


    #def method ,get train_dataloader, valid_dataloader
    def _get_dataloader(self,dataset):
        dataset.set_format(type='torch')
        # use DataCollatorWithPadding to pad the sequences to the same length
        dataloader = DataLoader(
            dataset,
            batch_size=self.train_config.batch_size,
            shuffle=True,
            collate_fn=self.collate_fn)
        return dataloader

    def evaluate(self) -> dict:
        dataset=self.valid_dataset
        dataloader = self._get_dataloader(dataset)
        self.model.eval()
        total_loss = 0
        #所有数据真实标签和预测标签
        all_labels, all_preds = [], []
        with torch.no_grad():
            for inputs in tqdm(dataloader, desc="Evaluating"):
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                loss = outputs.loss
                total_loss += loss.item()
                #预测分类结果
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)
                all_preds.extend(preds.tolist())
                all_labels.extend(inputs["labels"].tolist())
            loss = total_loss / len(dataloader)
            #metrics本身也是个字典
            metrics=self.compute_metrics(all_labels, all_preds)
            return {'loss': loss,  **metrics}
    #to  prevent overfitting, use evaluation for early stopping
    def train(self):
        #加载检查点，读档
        self._load_checkpoint()
        train_dataloader=self._get_dataloader(self.train_dataset)
        for epoch in range(self.train_config.epochs):
            print(f"Epoch {epoch+1}/{self.train_config.epochs}")
            for inputs in tqdm(train_dataloader,desc=f"Epoch {epoch+1}"):
                this_loss=self._train_one_batch(inputs)

                if self.step % self.train_config.save_steps == 0:
                    #记录损失
                    tqdm.write(f"Step {self.step}: loss={this_loss:.4f}")
                    self.writer.add_scalar('loss', this_loss, self.step)
                    #验证，得到验证指标
                    metrics = self.evaluate()
                    metrics_str = '|'.join([f"{k}:{v :.4f}" for k, v in metrics.items()])
                    tqdm.write(f"Evaluation: {metrics_str}")

                    #"early stop": depend on metrics and train_loss to decide whether to save the model
                    if self._should_stop(metrics):
                        tqdm.write("Early stopping")
                        return
                    #保存检查点（存档）
                    self._save_checkpoint()
                self.step += 1

    #early stopping method
    def _should_stop(self, metrics)-> bool:
        metrics=metrics[self.train_config.early_stopping_metric]
        score=-metrics if self.train_config.early_stopping_metric == 'loss' else metrics
        if score > self.early_stopping_score:
            self.early_stopping_score = score
            self.tolerance_counter = 0
            self.model.save_pretrained(str(Path(self.train_config.output_dir)/"best_model"))
            return  False
        else:
            self.tolerance_counter += 1
            if self.tolerance_counter >= self.train_config.early_stopping_patience:
                return True
            else:
                return False
    # train one batch
    def _train_one_batch(self, inputs):
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        #开启精度调节autocast，device——type要求为str,传入的是一个device对象；
        with torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.train_config.use_amp):
            #前向传播
            outputs = self.model(**inputs)
            #获取损失
            loss = outputs.loss
        #反向传播,py规定放在autocast外面,调用缩放器scaler
        self.scaler.scale(loss).backward()
        #如果梯度中不包含 inf 或 NaN，才会执行 optimizer.step() 更新参数
        # 如果包含 inf 或 NaN，缩放因子回退到到上次缩放，step()会被跳过，避免错误更新
        self.scaler.step(self.optimizer)
        #更新scaler缩放因子,根据前一步是否有nan和inf来判断是否跟新缩放因子（放大/不变）
        self.scaler.update()
        #清空梯度
        self.optimizer.zero_grad()
        return loss.item()
    #保存检查点的函数
    def _save_checkpoint(self):
        #定义字典保存检查点
        checkpointdict={
            'model_state_dict':self.model.state_dict(),
            'optimizer_state_dict':self.optimizer.state_dict(),
            'scaler_state_dict':self.scaler.state_dict(),
            'step':self.step,
            'early_stop_score':self.early_stopping_score,
            'early_stop_counter':self.tolerance_counter
        }
        #保存到文件
        torch.save(checkpointdict,self.checkpoint_path)
        tqdm.write("保存模型")
    #加载检查点函数
    def _load_checkpoint(self):
        #判断检查点路径是否存在
        if self.checkpoint_path.exists():
            tqdm.write('发现检查点，加载检查点开始训练')
            checkpoint=torch.load(self.checkpoint_path)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            self.early_stopping_score=checkpoint['early_stop_score']
            self.tolerance_counter=checkpoint['early_stop_counter']
        else:
            tqdm.write('没有发现到检查点')





def train():
    print('开始运行')
    # 1  device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('开始加载分词器')
    # 2  tokenizer
    tokenizer=AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    #3  load labels
    print('加载标签')
    with open(MODEL_DIR/LABELS_FILE, "r", encoding="utf-8") as f:
        label_list=f.read().splitlines()
    id2label={i:label for i,label in enumerate(label_list)}
    label2id= {label:i for i,label in enumerate(label_list)}
    print("加载模型")
    #4  model
    #Auto default Binary Classification,use num_labels=n to multi-class
    model=AutoModelForSequenceClassification.from_pretrained(
        BERT_MODEL_NAME,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id
        )
    print('模型加载完成')

    #metrics function
    def compute_metrics(all_labels, all_preds)->dict:
        acc=accuracy_score(all_labels, all_preds)
        f1=f1_score(all_labels, all_preds, average='weighted')
        return {'accuracy': acc, 'f1': f1}
    #config
    train_config=TrainConfig()
    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer, padding=True, return_tensors='pt')
    train_dataset=get_dataset(ds_type='train')
    valid_dataset=get_dataset(ds_type='valid')#select测试用
    trainer=Trainer(model=model,
                    train_dataset=train_dataset,
                    valid_dataset=valid_dataset,
                    device=device,
                    collate_fn=collate_fn,
                    train_config=train_config,
                    compute_metrics=compute_metrics
                    )
    trainer.train()

if __name__=='__main__':
    train()