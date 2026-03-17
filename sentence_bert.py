# -*- coding: utf-8 -*-
# @Time    : sentence_bert
# @Author  : phylosopher
# @File    : 
# @Project : MCR_ALS
# @Software: PyCharm
from operator import truediv

import numpy as np
import torch
from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModel
import json
from sklearn.metrics.pairwise import cosine_similarity
"""
Sentence-BERT 句嵌入模型实践
基于博客：https://blog.csdn.net/Gaga246/article/details/143068118
"""
import os
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from transformers import AutoTokenizer, AutoModel
import torch
tokenizer = AutoTokenizer.from_pretrained('./sentence-transformers')
model = AutoModel.from_pretrained('./sentence-transformers')

sentences = ['中午我想吃清蒸鲈鱼', '天气预报说明天下雨', '食堂的餐饭不好吃', '我做了红烧鱼作为中午的饭菜']
encoded_input = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt')

with torch.no_grad():
    model_output = model(**encoded_input)

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask']).cpu().numpy()

def init_model():
    global model, tokenizer
    model_path = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModel.from_pretrained(model_path)
        print("model loaded")
        return True
    except:
        print("model not loaded")
        return False