from configuration.config import *
from datasets import load_dataset, ClassLabel, Features, Value
from transformers import AutoTokenizer

def preprocess():
    print("Preprocessing...")
    data_features = Features({
        'text_a': Value('string'),
        'label': Value('string')
    })
    # load dataset
    dataset_dict=load_dataset(
        'csv',
        data_files={
            'train':str(RAW_DATA_DIR/RAW_TRAIN_DATA_FILE),
            'test':str(RAW_DATA_DIR/RAW_TEST_DATA_FILE),
            'valid':str(RAW_DATA_DIR/RAW_VALID_DATA_FILE)
        },
        delimiter='\t',
        encoding="utf-8",
        features = data_features
    )
    print("Filter")
    dataset_dict=dataset_dict.filter(lambda x:x['text_a'] is not None and x['label'] is not None)
    print("Classify label")
    #classify label
    label_list=sorted(set(dataset_dict['train']['label']))
    #transform label to classlabel
    dataset_dict=dataset_dict.cast_column("label",ClassLabel(names=label_list))
    #save id->label mapping file
    with open(MODEL_DIR/LABELS_FILE, "w", encoding="utf-8") as f:
        f.write('\n'.join(label_list))
    #load tokenizer
    tokenizer=AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    #handel text
    def batch_encode(batch):
        output=tokenizer(
            text=batch['text_a'],
            truncation=True,
        )
        #cant use text_target parameter, because it is an exlusive parameter for seq2seq model
        output['labels']=batch['label']#add labels,manually
        return output
    dataset_dict=dataset_dict.map(batch_encode,batched=True,remove_columns=['label','text_a'])
    print(dataset_dict['train'][0:2])
    #save dataset
    dataset_dict.save_to_disk(PROCESSED_DATA_DIR)
if __name__ == '__main__':
    preprocess()