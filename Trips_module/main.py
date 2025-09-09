import datetime, os
import argparse, logging
import numpy as np
import shutil
from numpy import random
import torch
import torch.nn as nn
import dgl
from torch_geometric.nn.models import GCN
from data_prepare import Data
from model import SeqPred, SlotEncoding, GeoGCN, DatasetPrePare, EarlyStopping
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from time import time
from pathlib import Path
import re
import glob
import pandas as pd
import folium
from Results_visualization import find_acc

def extract_results():
    with open(os.path.join("best.txt"),"r") as file :
        for line in file.readlines():
            if line[:4] == "test":
                res = find_acc(line, "Acc@1:")
    return res

def loc_to_lat_lng(loc_id):
    df = pd.read_csv('data/TMD_ch/loc.csv', names=['loc_ID', 'latitude', 'longitude', 'loc_new_ID'], sep=',', header=0)
    row = df.loc[df['loc_new_ID']==loc_id]
    return [row['latitude'].iloc[0], row['longitude'].iloc[0]]


def visualize(args, result_dir, valid_loader, data, max_len, time_emb_model, user_emb_model, 
             loc_emb_model, geogcn_model, transformer_encoder_model,device):
    user_emb_model.eval()
    loc_emb_model.eval()
    geogcn_model.eval()
    transformer_encoder_model.eval()
    loc_emb = loc_emb_model(torch.tensor(data.loc_emb).to(device)) if args.is_space2vec else loc_emb_model(torch.tensor(range(data.loc_num)).to(device))
    loc_emb = geogcn_model(loc_emb)
    if not os.path.exists(result_dir): os.makedirs(result_dir)
    for b, data_b in enumerate(valid_loader): 
        batch_emb, labels_emb, labels_loc = batch_seq_emb(args, data_b, max_len, loc_emb, time_emb_model, user_emb_model, device)
        seq_out = transformer_encoder_model(batch_emb)
        pred_loc = seq_out[-1,:,:]
        _, idxx = pred_loc.data.topk(20, dim=-1)
        idxx = idxx.detach().cpu().numpy()
        indices = torch.argsort(pred_loc, descending=True)
        indices = indices.detach().cpu().numpy()
        kw_2 = {"prefix": "fa", "color": "red", "icon": "star"}
        icon_2 = folium.Icon( **kw_2)
        for i,indices in enumerate(idxx):
            map = folium.Map(location=[43.716667, 10.400000], zoom_start=13)
            
            for t, loc in enumerate(data_b[i][0]):
                point = loc_to_lat_lng(loc[0])
                folium.CircleMarker(location = point, color = 'black',  radius=5, fill = True).add_to(map)
                if t!=0:
                    folium.PolyLine(
                        locations=[old_point, point],
                        color="black",
                        weight=2
                    ).add_to(map)
                old_point = point

            point = loc_to_lat_lng(indices[0]) 
            folium.Marker(point, icon = icon_2, popup='guess').add_to(map)

            point = loc_to_lat_lng(labels_loc[i])
            folium.CircleMarker(location=point, radius = 8, color = 'green', popup='real', fill = True).add_to(map)

            if indices[0]==labels_loc[i]:
                name = 'T'
            else:
                name = 'F'
            map.save(os.path.join(result_dir, name+'_map_'+str(i)+'.html'))

def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dgl.seed(seed)

def increment_path(path, exist_ok=False, sep='', mkdir=True):
    """
    Increment file or directory path, i.e. runs/exp --> runs/exp{sep}2, runs/exp{sep}3, ... etc.
    :param path: file or directory path to increment
    :param exist_ok: existing project/name ok, do not increment
    :param sep: separator for directory name
    :param mkdir: create directory
    :return: incremented path
    """
    path = Path(path)  # os-agnostic
    if path.exists() and not exist_ok:
        suffix = path.suffix
        path = path.with_suffix('')
        dirs = glob.glob(f"{path}{sep}*")  # similar paths
        matches = [re.search(rf"%s{sep}(\d+)" % path.stem, d) for d in dirs]
        i = [int(m.groups()[0]) for m in matches if m]  # indices
        n = max(i) + 1 if i else 2  # increment number
        path = Path(f"{path}{sep}{n}{suffix}")  # update path
    dir_ = path if path.suffix == '' else path.parent  # directory
    if not dir_.exists() and mkdir:
        dir_.mkdir(parents=True, exist_ok=True)  # make directory
    return path

def batch_seq_emb(args, data_b, max, loc_emb, pos_emb, user_emb_model, device):
    traj_n = len(data_b) #batch
    batch_input_emb = []
    batch_labels = []
    labels = []
    src_lengths = []
    for i in range(traj_n):        
        if len(data_b[i][0]) <= max:
            # traj_forward
            '''
            infrmazioni della traiettoria fino alla n-1esima visita
            '''
            # traj_labels
            '''
            informazioni della traiettoria dalla 1 alla n-esima visita
            rispetto alla traj_forward gli indici sonp shiftati di 1 
            '''
            traj_forward = np.array(data_b[i][0])
            traj_labels = np.array(data_b[i][1])
        else:
            traj_forward = np.array(data_b[i][0][-max:])
            traj_labels = np.array(data_b[i][1][-max:])
        '''
        -loc:
        informazione relativa alle località visiche visitate lungo la traiettoria
        -loc_labels:
        informazione relativa alle località visitate, ma shiftate di 1 
        -timeslot:
        ???
        -day_of_week:
        informazioen del giorno della settimana in cui è visitata la specifica location (infatti indice che va da 1 a 7)
        '''
        loc  = traj_forward[:, 0]
        loc_labels = traj_labels[:, 0]
        timeslot = traj_forward[:, 1]
        day_of_week = traj_forward[:, -1]
        '''
        loc_s_emb:
        viene eseguita una trasformazione all'embedding attraverso quella cosa fica di cui parla l'articolo
        cioè l'hyper-graph che elabora le informazioni di nodo e ti sputa fuori degli embedding più fiki
        '''
        loc_s_emb = loc_emb[loc] #shape:traj_len * hidden_dim
        '''
        timeslot_emb:
        viene embeddata anche la dimensione temporale 
        '''
        timeslot_emb = pos_emb(torch.tensor(timeslot).to(device))
        '''
        dw_embed:
        viene embeddato il day_of_week
        '''
        dw_emb = pos_emb(torch.tensor(day_of_week).to(device))
                
        user_emb = user_emb_model(torch.tensor(data_b[i][2]).to(device)).unsqueeze(0)
        

        if args.week == 1 and args.day == 1:
            input_emb = loc_s_emb + timeslot_emb + dw_emb + user_emb
        elif args.week == 1 and args.day == 0:
            input_emb = loc_s_emb + dw_emb + user_emb
        elif args.week == 0 and args.day == 1:
            input_emb = loc_s_emb + timeslot_emb + user_emb
        elif args.week == 0 and args.day == 0:
            input_emb = loc_s_emb + user_emb
        batch_input_emb.append(input_emb)
        batch_labels.append(torch.tensor(loc_labels).to(device))
        src_lengths.append(len(data_b[i][0]))    
        labels.append(loc_labels[-1])                
    batch_pad_emb = pad_sequence(batch_input_emb, batch_first=False, padding_value=0)
    batch_labels_pad = pad_sequence(batch_labels, batch_first=False, padding_value=-1)
    return batch_pad_emb, batch_labels_pad, labels 

def cal_acc_mrr(idxx, label, indices):
    acc = np.zeros((4, 1)) #top20 10 5 1
    mrr = 0
    for j, p in enumerate(idxx):
        t = label[j]
        if t in p:
            acc[0] += 1 #@20
            pos = np.argwhere(p == t)
            if pos >= 10:
                continue
            elif pos >= 5 and pos < 10:
                acc[1] += 1 #@10
            elif pos >= 1 and pos < 5:
                acc[1] += 1 #@10
                acc[2] += 1 #@5
            else:
                acc[1] += 1 #@10
                acc[2] += 1 #@5
                acc[3] += 1 #@1

    for i, loc_id in enumerate(label):
        id = np.argwhere(indices[i] == loc_id)
        mrr += 1 / (id + 1)
    acc_20 = acc[0] / len(label)
    acc_10 = acc[1] / len(label)
    acc_5 = acc[2] / len(label)
    acc_1 = acc[3] / len(label)
    mrr = mrr / len(label)
    return acc_1, acc_5, acc_10, acc_20, mrr

def evaluate(args, valid_loader, data, max_len, time_emb_model, user_emb_model, 
             loc_emb_model, geogcn_model, transformer_encoder_model, loss_fn, device):
    user_emb_model.eval()
    loc_emb_model.eval()
    geogcn_model.eval()
    transformer_encoder_model.eval()
    loc_emb = loc_emb_model(torch.tensor(data.loc_emb).to(device)) if args.is_space2vec else loc_emb_model(torch.tensor(range(data.loc_num)).to(device))
    loc_emb = geogcn_model(loc_emb)
    loss_list = []
    acc_list_1 = [] #Top 1
    acc_list_5 = [] #Top 5
    acc_list_10 = []
    acc_list_20 = []
    mrr_list = []
    for b, data_b in enumerate(valid_loader): 
        batch_emb, labels_emb, label_loc = batch_seq_emb(args, data_b, max_len, loc_emb, time_emb_model, user_emb_model, device)
        seq_out = transformer_encoder_model(batch_emb)
        loss_b = loss_fn(seq_out.transpose(1, 2), labels_emb)
        pred_loc = seq_out[-1,:,:]
        _, idxx = pred_loc.data.topk(20, dim=-1)
        idxx = idxx.detach().cpu().numpy()
        indices = torch.argsort(pred_loc, descending=True)
        indices = indices.detach().cpu().numpy()
        acc1, acc5, acc10, acc20, mrr = cal_acc_mrr(idxx, label_loc, indices)
        acc_list_1.append(acc1)
        acc_list_5.append(acc5)
        acc_list_10.append(acc10)
        acc_list_20.append(acc20)
        mrr_list.append(mrr)
        loss_list.append(loss_b.detach().cpu().numpy())
    epoch_acc1 = np.mean(acc_list_1)
    epoch_acc5 = np.mean(acc_list_5)
    epoch_acc10 = np.mean(acc_list_10)
    epoch_acc20 = np.mean(acc_list_20)
    epoch_mrr = np.mean(mrr_list)
    epoch_loss = np.mean(loss_list)
    return epoch_acc1, epoch_acc5, epoch_acc10, epoch_acc20, epoch_mrr, epoch_loss

def beijing(sec, what):
    beijing_time = datetime.datetime.now() + datetime.timedelta(hours=8)
    return beijing_time.timetuple()
    
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ### Utilizza lo stesso seed per ogni proceso che ne necessita uno.
    setup_seed(args.seed)
    ### logging vario poco interessante
    result_dir = increment_path('TMD_geohashed_NoES_series/' + args.run_directory + str(args.enc_layer_num) +'-'+str(args.GeoGCN_layer_num)+'-'+ str(args.lr_patience), sep='-')
    if not os.path.exists(result_dir): os.makedirs(result_dir)
    shutil.copy("main.py", os.path.join(result_dir, 'main.py'))
    # text = input("write little description\n")
    # little_description = os.path.join(result_dir, 'description.txt')
    # s = open(little_description, 'a')
    # s.write(text)
    # s.close()
    logging.Formatter.converter = beijing
    log_name=(datetime.datetime.now() + datetime.timedelta(hours=8)).strftime('%Y-%m-%d')
    logname = args.log_name + log_name + '.log'
    logging.basicConfig(
        format='%(asctime)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        level=20,
        filename=os.path.join(result_dir, logname),
        filemode='a'
        ) 
    best_result = os.path.join(result_dir, 'best.txt')  
    f = open(best_result, 'a')
    f.write('-----------dataset:' + args.dataset +'----------------\n')
    f.write('enc_layer:'+' '+str(args.enc_layer_num)+' '+'GeoGCN_layer:'+' '+str(args.GeoGCN_layer_num)+' '+'lr:'+' '+str(args.lr)+' '+'weight_decay:'+' '+str(args.weight_decay)+' '+'hidden_dim:'+' '+str(args.hidden_dim)+' '+'enc_ffn_hdim:'+str(args.enc_ffn_hdim)+'\n')
    f.write('epochs:'+' '+str(args.epochs)+' '+'gcn_drop:'+' '+str(args.gcn_drop)+' '+'enc_drop:'+' '+str(args.enc_drop)+' '+'enc_nhead:'+' '+str(args.enc_nhead)+'\n')
    f.write('is_att:'+' '+str(args.is_att)+' '+'geo_w:'+' '+str(args.geo_w)+' '+'tran_w:'+' '+str(args.tran_w)+' '+'batch:'+' '+str(args.batch)+' '+'traj_max_len:'+' '+str(args.traj_max_len)+'\n')
    f.write('early_patience:'+' '+str(args.patience)+' '+'lr_patience:'+' '+str(args.lr_patience)+' '+'is_lightgcn:'+' '+str(args.is_lightgcn)+' '+'is_sgc:'+' '+str(args.is_sgc)+'\n')
        
    logging.log(23, args)
    logging.log(23,f"---------------------dataset: {args.dataset}---------------------------------------")
    logging.log(23,f"enc_layer: {args.enc_layer_num} GeoGCN_layer: {args.GeoGCN_layer_num} lr: {args.lr} weight_decay: {args.weight_decay} hidden_dim: {args.hidden_dim} enc_ffn_hdim: {args.enc_ffn_hdim}")
    logging.log(23,f"epochs: {args.epochs} gcn_drop: {args.gcn_drop} enc_drop: {args.enc_drop} enc_nhead:{args.enc_nhead}")
    logging.log(23,f"is_att: {args.is_att} geo_w: {args.geo_w} tran_w: {args.tran_w} batch: {args.batch} traj_max_len: {args.traj_max_len}")
    logging.log(23,f"early_patience:{args.patience} lr_patience:{args.lr_patience} is_lightgcn:{args.is_lightgcn} is_sgc:{args.is_sgc}")
    if args.early_stop:
        stopper = EarlyStopping(args.patience)
    
    ### Caricamento dati
    '''
    Il formato data ha diversi attributi:
     [(loc_id,,),(),()]
        forward : ???
        label   : ???
        user    : identifica l'user
    '''
    data = Data(args)
    ### Definizione dei vari modelli che prendono parte all'arhitettura:
    time_emb_model = SlotEncoding(args.hidden_dim, device=device)
    user_emb_model = nn.Embedding(data.user_num, args.hidden_dim).to(device)
    loc_emb_model = nn.Embedding(data.loc_num, args.hidden_dim).to(device)
    # loc_emb_model = nn.Embedding(data.loc_num, args.hidden_dim)
    # loc_emb_model = loc_emb_model.to(device)
    prs_graph_model = GCN(in_channels = args.hidden_dim, hidden_channels = args.hidden_dim, num_layers=4, out_channels = args.hidden_dim)
    geogcn_model = GeoGCN(data.loc_g, data.tran_edge_weight, args, device).to(device)

    transformer_encoder_model = SeqPred(data.loc_num, args, device).to(device)

    optimizer = torch.optim.Adam(params=list(user_emb_model.parameters()) +
                                  list(loc_emb_model.parameters()) +
                                  list(geogcn_model.parameters()) +
                                  list(transformer_encoder_model.parameters()),
                           lr=args.lr,
                           weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'max', verbose=True, factor=args.lr_factor, patience=args.lr_patience, min_lr=1e-7)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    
    ### Loading dei dati
    train_dataset = DatasetPrePare(data.train_forward, data.train_labels, data.train_user)
    train_loader = DataLoader(train_dataset, batch_size=args.batch,
                            shuffle=True, pin_memory=True, num_workers=0, collate_fn=lambda x:x)
    valid_dataset = DatasetPrePare(data.valid_forward, data.valid_labels, data.valid_user)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch,
                            shuffle=False, pin_memory=True, num_workers=0, collate_fn=lambda x:x)
    train_loss_list = []
    train_acc_list_1 = [] #Top 1
    train_acc_list_5 = [] #Top 5
    train_acc_list_10 = []
    train_acc_list_20 = []
    train_mrr_list = []
    
    start_time = time()
    last_time = start_time
    '''
    provare a togliere l'early stopping e fissare le epoche
    '''
    for epoch in range(args.epochs):
        user_emb_model.train()
        loc_emb_model.train()
        geogcn_model.train()
        transformer_encoder_model.train()
        '''
            dentro data_b ci sta la batch dei data
            in data ci sta:
            una prima traiettorie fatta da triplette (forward_i, ???_i, ???_i)
            una seconda traiettorie traslata di 1 (forward_{i+1}, ???_{i+1}, ???_{i+1})
        '''
        # print('controllo')
        for b, data_b in enumerate(train_loader): 
            '''
            loc_emb:
            viene eseguito un embeddingo dei luoghi fatto passare prima dal loc_embed_model, un semplice nn.Embedding,
            e successivamente pernil geogcn model (il grafo fico di cui si parlava)
            
            Inserire Separatamente le IMN inserendogliele a ogni giro di training
            fare un tot di giri di training per utente 
            cambiare graularità utilizzando geohashing
            Provare a avere cone labels iniziali non tensori OHE ma informazioni semantiche embeddate
            '''
            local_embeddings = []
            start_loc_emb = loc_emb_model(torch.tensor(range(data.loc_num)).to(device))
            loc_emb_ = geogcn_model(start_loc_emb)

            '''
            Provare a inserire anche le informazioni in più di frequenze di visitazioni e di viaggi all'interno 
            della elaborazione delle informazioni IMN
            '''

            for datum in data_b:
                user = datum[-1]
                usergraph = data.fetch_IMN(user)
                tmp = torch.zeros(loc_emb_.shape)
                loc_emb = prs_graph_model(start_loc_emb, edge_index = usergraph.edge_index)
                for x in usergraph.nodes:
                    tmp[x] = loc_emb[x]
                local_embeddings.append(tmp)
            
            '''
            Rilevanza dei POI: numero dei poi in 10 km o di poi simili in 10 km
            Forse da inserire all'interno delle informazioni di partenza della location
            '''

            local_embeddings = torch.stack(local_embeddings)
            loc_emb = torch.mean(local_embeddings, dim=0)

            if args.ggcn and args.IMN:
                loc_emb = loc_emb + loc_emb_ 
            elif args.ggcn:
                loc_emb = loc_emb_
            elif not args.IMN:
                loc_emb = start_loc_emb
            '''
            Pensare a delle cose che hanno bisogno di pochi dati.
            Un'idea sull gioco base e le estensioni:
            -Studiamo come aggiungendo le estensioni il modello diventa progressivamente più bravo su diversi task.
            '''
            batch_emb, labels_emb, label_loc = batch_seq_emb(args, data_b, args.traj_max_len, loc_emb, time_emb_model, user_emb_model, device)

            seq_out = transformer_encoder_model(batch_emb)
            loss_b = loss_fn(seq_out.transpose(1, 2), labels_emb)
            optimizer.zero_grad()
            loss_b.backward(retain_graph=True)
            optimizer.step()
            #计算ACC、MRR 
            pred_loc = seq_out[-1,:,:]
            _, idxx = pred_loc.data.topk(20, dim=-1)
            idxx = idxx.detach().cpu().numpy()
            indices = torch.argsort(pred_loc, descending=True)
            indices = indices.detach().cpu().numpy()
            acc1, acc5, acc10, acc20, mrr = cal_acc_mrr(idxx, label_loc, indices)
            train_acc_list_1.append(acc1)
            train_acc_list_5.append(acc5)
            train_acc_list_10.append(acc10)
            train_acc_list_20.append(acc20)
            train_mrr_list.append(mrr)
            train_loss_list.append(loss_b.detach().cpu().numpy())
        epoch_train_acc1 = np.mean(train_acc_list_1)
        epoch_train_acc5 = np.mean(train_acc_list_5)
        epoch_train_acc10 = np.mean(train_acc_list_10)
        epoch_train_acc20 = np.mean(train_acc_list_20)
        epoch_train_mrr = np.mean(train_mrr_list)
        epoch_train_loss = np.mean(train_loss_list)
        
        val_perf = evaluate(args, valid_loader, data, args.traj_max_len, time_emb_model, user_emb_model, 
                            loc_emb_model, geogcn_model, transformer_encoder_model, loss_fn, device)
        monitor_loss = val_perf[-1]
        monitor_score = np.sum(val_perf[0:4])
        lr_scheduler.step(monitor_score)

        # if epoch % args.print_interval == 0:
        #     duration = time() - last_time
        #     last_time = time()
        #     logging.log(23,f"Epoch {epoch} valid:loss = {val_perf[-1]:.6f} Score: {np.sum(val_perf[0:4]):.4f} Acc@20:{val_perf[3]:.4f} Acc@10:{val_perf[2]:.4f} Acc@5:{val_perf[1]:.4f} Acc@1:{val_perf[0]:.4f} MRR:{val_perf[-2]:.4f} {duration:.3f} sec")    
        
        if args.early_stop and epoch != 0:
            if stopper.step(monitor_score, monitor_loss, user_emb_model, loc_emb_model, geogcn_model, transformer_encoder_model, epoch, result_dir):
                break  
    
    runtime = time() - start_time
    torch.cuda.empty_cache()
    if args.early_stop:
        logging.log(21, f"best epoch: {stopper.best_epoch}, best val acc:{stopper.best_score * 100:.4f}, val_loss:{stopper.best_epoch_val_loss:.6f}, ({runtime:.3f} sec)")
    if args.early_stop:
        state_dict = torch.load(os.path.join(result_dir, 'checkpoint.pt'))
        user_emb_model.load_state_dict(state_dict['user_emb_model_state_dict'])   
        loc_emb_model.load_state_dict(state_dict['loc_emb_model_state_dict'])   
        geogcn_model.load_state_dict(state_dict['geogcn_model_state_dict'])   
        transformer_encoder_model.load_state_dict(state_dict['transformer_encoder_model_state_dict'])    
    test_dataset = DatasetPrePare(data.test_forward, data.test_labels, data.test_user)
    test_loader = DataLoader(test_dataset, batch_size=args.batch,
                            shuffle=False, pin_memory=True, num_workers=0, collate_fn=lambda x:x)
    test_perf = evaluate(args, test_loader, data, args.traj_max_len, time_emb_model, user_emb_model, 
                            loc_emb_model, geogcn_model, transformer_encoder_model, loss_fn, device)
    # visualize(args, os.path.join(result_dir, "maps"), test_loader, data, args.traj_max_len, time_emb_model, user_emb_model, 
    #                         loc_emb_model, geogcn_model, transformer_encoder_model, device)
    logging.log(23,f"test:  loss = {test_perf[-1]:.6f} Acc@20:{test_perf[3]:.4f} Acc@10:{test_perf[2]:.4f} Acc@5:{test_perf[1]:.4f} Acc@1:{test_perf[0]:.4f} MRR:{test_perf[-2]:.4f} {runtime:.3f} sec")    
    if args.early_stop:
        f.write('valid: Best epoch: '+str(stopper.best_epoch) +' score: ' +str(float('%0.4f'%(stopper.best_score*100)))+' loss: '+str(stopper.best_epoch_val_loss)+'\n')
    f.write('test Acc@20: '+str(float('%0.4f'%test_perf[3]))+' Acc@10: '+str(float('%0.4f'%test_perf[2]))+' Acc@5: '+str(float('%0.4f'%test_perf[1]))+' Acc@1: '+str(float('%0.4f'%test_perf[0]))+' MRR: '+str(float('%0.4f'%test_perf[4]))+'\n')
    f.write(str(float('%0.2f'%runtime))+'sec'+'\n')
    f.close()  


if __name__ == '__main__':
    for seed in range (20):
        for (week, day) in [(0,0),(0,1),(1,0),(1,1)]:
            for (IMN, ggcn) in [(0,0),(0,1),(1,0),(1,1)]:
                runname = "week"+str(week)+"day"+str(day)+"IMN"+str(IMN)+"ggcn"+str(ggcn)+"seed"+str(seed)
                parser = argparse.ArgumentParser(description='GaGASAN')
                parser.add_argument('--dataset', type=str, default='./data/TMD_ch_gh', help='FS_NYC, FS_TKY')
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
                parser.add_argument('--seed', type=int, default=seed, help="seed for our system")
                parser.add_argument('--print_interval', type=int, default=1, help="the interval of printing in training")
                parser.add_argument('--week', type=int, default=week, help="1: week time embedding")
                parser.add_argument('--day', type=int, default=day, help="1: day time embedding")
                parser.add_argument('--time_wd', type=int, default=0, help="1: week and day time embedding")
                parser.add_argument('--log_name', type=str, default='log', help="Name for logging")
                parser.add_argument('--run_directory', type=str, default=runname, help="run directory")
                parser.add_argument('--early_stop', action='store_true', default=False,
                                    help="indicates whether to use early stop or not")
                parser.add_argument("--is_lightgcn", action='store_true', default=True, help="whether to use LightGcn")
                parser.add_argument("--is_att", action='store_true', default=True, help="whether to use attention to fuse loc features")
                parser.add_argument("--is_sgc", action='store_true', default=True, help="whether to use relu in geogcn update, False: use")
                parser.add_argument("--is_space2vec", action='store_true', default=False, help="added by hand due to error(JOY)")
                parser.add_argument("--ggcn", action='store_true', default=ggcn, help="if geogcn is to be used(JOY)")
                parser.add_argument("--IMN", action='store_true', default=IMN, help="if IMN is to be used(JOY)")
                args = parser.parse_args()
                main(args)