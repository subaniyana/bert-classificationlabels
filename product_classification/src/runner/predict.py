import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from configuration.config import *


class Predictor:
    #初始化传入model，tokenizer
    def __init__(self,device,tokenizer,model):
        self.model=model
        self.tokenizer=tokenizer
        self.device=device

    def predict(self,texts:str|list):
        is_str=False
        #统一数据格式，如果是字符串就转化为列表
        if isinstance(texts,str):
            texts=[texts]
            is_str=True

        inputs=self.tokenizer(texts,padding=True,truncation=True,return_tensors='pt')
        inputs={k:v.to(self.device) for k,v in inputs.items() }
        with torch.no_grad():
            outputs=self.model(**inputs)
        preds=torch.argmax(outputs.logits,dim=-1).tolist()
        labels=[self.model.config.id2label[pred_id] for pred_id in preds]
        if is_str:
            return labels[0]
        return labels
def predict():
    # 1  device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 2  tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    # 4  model
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR/'best_model').to(device)
    predictor=Predictor(model=model,tokenizer=tokenizer,device=device)
    text="瓦伦丁Wurenbacher小麦西柚啤酒500ml*12听整箱装德国原装进口果啤"
    result=predictor.predict(text)
    print(result)
    texts=['800G合生元派星较大婴儿配方奶粉','潘婷氨基酸无硅油洗发水微米净透排浊赋能530g去油强韧清爽','gb好孩子婴儿面霜保湿润肤乳柔新生舒润50']
    result=predictor.predict(texts)
    print(result)
if __name__=='__main__':
    predict()