'''
程序入口
'''
from argparse import ArgumentParser#参数解析器
from sys import argv

if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument('action',choices=['train','predict','preprocess','evaluate','serve'])
    #解析参数

    arg=parser.parse_args()
    action=arg.action
    match action:
       case 'train':
            from runner.train import train
            train()
       case 'predict':
            from runner.predict import predict
            predict()
       case 'preprocess':
            print("Invalid argument")
            from process.preprocess import preprocess
            preprocess()
       case 'evaluate':
            from runner.evaluate import evaluate
            evaluate()
       case 'serve':
            from web.app import serve
            serve()
