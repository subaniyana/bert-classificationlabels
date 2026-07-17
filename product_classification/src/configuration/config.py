from pathlib import Path    # 路径定义

# 1. 目录路径
# 项目根目录
ROOT_DIR = Path(__file__).parent.parent.parent
# 数据目录
RAW_DATA_DIR = ROOT_DIR / 'data' / 'raw'
PROCESSED_DATA_DIR = ROOT_DIR / 'data' / 'processed'
# 模型目录
MODEL_DIR = ROOT_DIR / 'checkpoint'
# 日志目录
LOG_DIR = Path('/root/tf_logs')  # 日志目录

# 2. 文件
RAW_TEST_DATA_FILE = 'test.txt'
RAW_VALID_DATA_FILE = 'valid.txt'
RAW_TRAIN_DATA_FILE = 'train.txt'

BEST_MODEL = 'best_model.pt'    # 最优模型参数文件
BERT_MODEL_NAME = "google-bert/bert-base-chinese"  # 分类任务使用bert预训练模型名称
LABELS_FILE='id2label.txt'

# 3. 超参数
SEQ_LEN = 128     # 序列长度
BATCH_SIZE = 32
EMBEDDING_SIZE = 128
HIDDEN_SIZE = 768

LEARNING_RATE = 1e-5#微调模型学习率要小
EPOCHS = 5
