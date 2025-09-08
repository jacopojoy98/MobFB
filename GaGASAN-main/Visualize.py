import datetime, os
import argparse, logging
import numpy as np
from numpy import random
import torch
import torch.nn as nn
import pandas as pd
import dgl
from data_prepare import Data
from model import SeqPred, SlotEncoding, GeoGCN, DatasetPrePare, EarlyStopping
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from time import time
from pathlib import Path
import re
import glob
from main import setup_seed, increment_path, batch_seq_emb, visualize
import folium 

def post_process(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ### Utilizza lo stesso seed per ogni proceso che ne necessita uno.
    setup_seed(args.seed)
    ### logging vario poco interessante
    result_dir = increment_path('run-TKY/' + args.run_directory + str(args.enc_layer_num) +'-'+str(args.GeoGCN_layer_num)+'-'+ str(args.lr_patience), sep='-')
    if not os.path.exists(result_dir): os.makedirs(result_dir)

    data = Data(args)
    ### Definizione dei vari modelli che prendono parte all'arhitettura:
    time_emb_model = SlotEncoding(args.hidden_dim, device=device)
    user_emb_model = nn.Embedding(data.user_num, args.hidden_dim).to(device)
    loc_emb_model = nn.Embedding(data.loc_num, args.hidden_dim).to(device)
    geogcn_model = GeoGCN(data.loc_g, data.tran_edge_weight, args, device).to(device)
    transformer_encoder_model = SeqPred(data.loc_num, args, device).to(device)
    # faccio il load
    model_dict = "run-TKY/Ablation-R-1-2-10-4"
    state_dict = torch.load(os.path.join(model_dict, 'checkpoint.pt'))
    user_emb_model.load_state_dict(state_dict['user_emb_model_state_dict'])   
    loc_emb_model.load_state_dict(state_dict['loc_emb_model_state_dict'])   
    geogcn_model.load_state_dict(state_dict['geogcn_model_state_dict'])   
    transformer_encoder_model.load_state_dict(state_dict['transformer_encoder_model_state_dict'])  

    # Carico il dataset di test
    test_dataset = DatasetPrePare(data.test_forward, data.test_labels, data.test_user)
    test_loader = DataLoader(test_dataset, batch_size=args.batch,
                            shuffle=False, pin_memory=True, num_workers=0, collate_fn=lambda x:x)
    
    visualize(args,result_dir, test_loader, data, args.traj_max_len, time_emb_model, user_emb_model, 
                            loc_emb_model, geogcn_model, transformer_encoder_model, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GaGASAN')
    parser.add_argument('--dataset', type=str, default='./data/TMD_ch', help='FS_NYC, FS_TKY')
    parser.add_argument("--batch", type=int, default=1500, help="TransformerEncoder batch")
    parser.add_argument("--traj_max_len", type=int, default=40, help="traj max length")
    parser.add_argument("--dist", type=int, default=1000, help="500, 1000, 1500, 2000")
    parser.add_argument("--enc_nhead", type=int, default=1, help="TransformerEncoderLayer Attention head number")
    parser.add_argument("--enc_ffn_hdim", type=int, default=1024, help="TransformerEncoderLayer FFN hidden dim")
    parser.add_argument("--gcn_drop", type=float, default=0.2, help="GeoGCN dropout probability")
    parser.add_argument("--enc_drop", type=float, default=0.3, help="Encoder dropout probability")
    parser.add_argument('--hidden_dim', type=int, default=128, help='Model Layer connection dim')      
    parser.add_argument('--geo_w', type=float, default=1, help='loc feture fuse geo-edge weight')   
    parser.add_argument('--tran_w', type=float, default=0, help='loc feture fuse trans-edge weight')       
    parser.add_argument('--enc_layer_num', type=int, default=1, help='Number of TransformerEncoder layers.')     
    parser.add_argument('--GeoGCN_layer_num', type=int, default=2, help='Number of Conv layers.')     
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate.')
    parser.add_argument('--lr_factor', type=float, default=0.1, help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=1e-3, help='Weight decay (L2 loss on parameters).')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs to train.')
    parser.add_argument('--patience', type=int, default=20, help='Patience in early stopping')
    parser.add_argument('--lr_patience', type=int, default=10, help='Patience in early stopping')
    parser.add_argument('--seed', type=int, default=42, help="seed for our system")
    parser.add_argument('--print_interval', type=int, default=1, help="the interval of printing in training")
    parser.add_argument('--week', type=int, default=0, help="1: week time embedding")
    parser.add_argument('--day', type=int, default=0, help="1: day time embedding")
    parser.add_argument('--time_wd', type=int, default=0, help="1: week and day time embedding")
    parser.add_argument('--log_name', type=str, default='log', help="Name for logging")
    parser.add_argument('--run_directory', type=str, default='Visualize-', help="run directory")
    parser.add_argument('--early_stop', action='store_true', default=True,
                        help="indicates whether to use early stop or not")
    parser.add_argument("--is_lightgcn", action='store_true', default=True, help="whether to use LightGcn")
    parser.add_argument("--is_att", action='store_true', default=True, help="whether to use attention to fuse loc features")
    parser.add_argument("--is_sgc", action='store_true', default=True, help="whether to use relu in geogcn update, False: use")
    parser.add_argument("--is_space2vec", action='store_true', default=False, help="added by hand due to error(JOY)")
    args = parser.parse_args()
    
    post_process(args)