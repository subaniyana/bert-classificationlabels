'''
服务类
'''

class TitleService:
    def __init__(self,predictor):
        self.predictor=predictor
    def predict(self,title):
        '''
        预测接口
        '''
        return self.predictor.predict(title)