from pydantic import BaseModel
'''
类定义层
'''
class Title(BaseModel):
    text:str

#预测结果类别返回
class Category(BaseModel):
    category:str