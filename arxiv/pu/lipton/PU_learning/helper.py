import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils import data

# import torchvision
import torchvision.transforms as transforms

import numpy as np
from PIL import Image
import os

from data_helper import * 
from model_helper import * 
# import spacy
import string
from tqdm import tqdm
from unidecode import unidecode
shuffle=True

def clean_text(text):
    # replace bad things we know how to; remove all other non-typable
    bad_dashes = ['—', '⁻', '–', '‑', '‐', '−']
    bad_apostrophes = ['’', '′', '‘']
    bad_left_quote = "“"
    bad_right_quote = "”"
    for bad_dash in bad_dashes:
        text = [t.replace(bad_dash, '-') for t in text]
    for bad_apostrophe in bad_apostrophes:
        text = [t.replace(bad_apostrophe, "'") for t in text]
    text = [t.replace(bad_left_quote, '"') for t in text]
    text = [t.replace(bad_right_quote, '"') for t in text]

    # text = [unidecode(t) for t in text]
    text = [re.sub(r"[\n\t]+", " ", t) for t in text] # consecutive tabs, newline
    # text = [re.sub(r"[ ]+", " ", t) for t in text] # consecutive spaces
    # text = [t.strip() for t in text] # leading, trailing whitespace

    # remove non-typable
    allowed = set(string.printable)
    text = [''.join(ch for ch in s if ch in allowed) for s in text]
    return text

class NegData(torch.utils.data.Dataset):
    """Labeled-negative dataset: symmetric to PosData but hardcodes targets=1."""
    def __init__(self, transform=None, target_transform=None, data=None,
                 index=None, data_type=None):
        self.transform = transform
        self.target_transform = target_transform
        self.data = data
        self.targets = np.ones(data.shape[0], dtype=np.int_)
        self.data_type = data_type
        self.index = index

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        index, img, target = self.index[idx], self.data[idx], self.targets[idx]
        if self.data_type == 'cifar':
            img = Image.fromarray(img)
        elif self.data_type == 'mnist':
            img = Image.fromarray(img, mode='L')
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return index, img, target


class PosData(torch.utils.data.Dataset):
    def __init__(self, transform=None, target_transform=None, data=None, \
            index=None, data_type=None):
        self.transform = transform
        self.target_transform = target_transform

        self.data=data
        self.targets = np.zeros(data.shape[0], dtype= np.int_)
        self.data_type = data_type
        self.index = index

    def __len__(self): 
        return len(self.targets)

    def __getitem__(self, idx):
        index, img, target = self.index[idx],  self.data[idx], self.targets[idx]
        
        if self.data_type == 'cifar' : 
            img = Image.fromarray(img)
        
        elif self.data_type =='mnist': 
            img = Image.fromarray(img, mode='L')

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)
    
        return index, img, target
    

class UnlabelData(torch.utils.data.Dataset): 
    def __init__(self, transform=None, target_transform=None, pos_data=None, \
            neg_data=None, index=None, data_type=None):
        self.transform = transform
        self.target_transform = target_transform

        self.data=np.concatenate((pos_data, neg_data), axis=0)
        self.true_targets = np.concatenate((np.zeros(pos_data.shape[0],  dtype= np.int_), np.ones(neg_data.shape[0],  dtype= np.int_)), axis=0)
        self.targets = np.ones_like(self.true_targets, dtype= np.int_)

        self.data_type = data_type
        self.index = index

    def __len__(self): 
        return len(self.targets)


    def __getitem__(self, idx):

        index, img, target, true_target = self.index[idx],  self.data[idx], self.targets[idx], self.true_targets[idx]
        
        if self.data_type == 'cifar' : 
            img = Image.fromarray(img)
        
        elif self.data_type =='mnist': 
            img = Image.fromarray(img, mode='L')

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)
    
        return index, img, target, true_target

def get_PUDataSplits(data_obj, pos_size, alpha, beta, data_type=None): 

    unlabel_size = int((1-beta)*pos_size/beta)
    # import pdb; pdb.set_trace()
    
    assert ((pos_size + int(unlabel_size*alpha)) <= len(data_obj.p_data)), "Check sizes again"
    assert ((int(unlabel_size*(1-alpha))) <= len(data_obj.n_data)), "Check sizes again"

    pos_data = data_obj.p_data[:pos_size]
    unlabel_pos_data = data_obj.p_data[pos_size: pos_size+ int(unlabel_size*alpha)]
    unlabel_neg_data = data_obj.n_data[:int(unlabel_size*(1-alpha))]

    # if alpha == 0: import pdb; pdb.set_trace()

    return PosData(transform=data_obj.transform, \
                target_transform=data_obj.target_transform, \
                data=pos_data, index=np.array(range(pos_size)), data_type=data_type), \
            UnlabelData(transform=data_obj.transform, \
                target_transform=data_obj.target_transform, \
                pos_data=unlabel_pos_data, neg_data=unlabel_neg_data, \
                index=np.array(range(unlabel_size)),data_type=data_type)

def get_PUDataSplits1(data_obj, data_type=None): # put all the mirrors in posdata; put all arxiv abstracts in unlabeled data as negatives

    return  PosData(transform=data_obj.transform, \
                    target_transform=data_obj.target_transform, \
                    data=data_obj.p_data, index=np.array(range(len(data_obj.p_data))), data_type=data_type), \
            UnlabelData(transform=data_obj.transform, \
                target_transform=data_obj.target_transform, \
                pos_data=data_obj.p_data[:0], neg_data=data_obj.n_data, \
                index=np.array(range(len(data_obj.n_data))),data_type=data_type)

def get_PNUDataSplits1(data_obj, data_type=None):
    """
    Like get_PUDataSplits1 but also returns a NegData loader for labeled negatives.
    Requires data_obj to be an IMDbBERTData_PNU instance (has .ln_data attribute).
    Returns (PosData, NegData, UnlabelData).
    """
    return (
        PosData(transform=data_obj.transform,
                target_transform=data_obj.target_transform,
                data=data_obj.p_data,
                index=np.array(range(len(data_obj.p_data))),
                data_type=data_type),
        NegData(transform=data_obj.transform,
                target_transform=data_obj.target_transform,
                data=data_obj.ln_data,
                index=np.array(range(len(data_obj.ln_data))),
                data_type=data_type),
        UnlabelData(transform=data_obj.transform,
                    target_transform=data_obj.target_transform,
                    pos_data=data_obj.p_data[:0],
                    neg_data=data_obj.n_data,
                    index=np.array(range(len(data_obj.n_data))),
                    data_type=data_type),
    )


def get_PUDataSplits2(data_obj, data_type=None):

    pos, un =  PosData(transform=data_obj.transform, \
                    target_transform=data_obj.target_transform, \
                    data=data_obj.p_data[:1], index=np.array(range(len(data_obj.p_data[:1]))), data_type=data_type), \
            UnlabelData(transform=data_obj.transform, \
                target_transform=data_obj.target_transform, \
                pos_data=data_obj.p_data[1:], neg_data=data_obj.n_data, \
                index=np.array(range(len(data_obj.n_data) + len(data_obj.p_data) - 1)),data_type=data_type)
    import pdb; pdb.set_trace()
    return pos, un

def get_PUDataSplits_paramveer_test(data_obj, alpha, data_type=None):
    pos_data = data_obj.p_data
    u_neg_data = data_obj.n_data
    u_pos_data = data_obj.u_p_data

    n_up = len(u_pos_data)
    n_un = len(u_neg_data)

    # add enough neg data to dilute u pos to alpha % of total val set
    to_add = int((n_up/alpha) - n_up) if alpha != 0 else n_un

    assert(to_add <= n_un), f"Invalid alpha {alpha}, to_add {to_add} > available negatives {n_un}"
    # if to_add > n_un: # subsample from  u_pos to make the ratio doable

    return PosData(transform=data_obj.transform, \
                   target_transform=data_obj.target_transform, \
                    data=pos_data, index=np.array(range(len(pos_data))), data_type=data_type), \
            UnlabelData(transform=data_obj.transform, \
                    target_transform=data_obj.target_transform, \
                    pos_data=u_pos_data if alpha != 0 else u_pos_data[:0], neg_data=u_neg_data[:to_add], \
                    index=np.array(range(to_add + n_up)), data_type=data_type)

def get_PNDataSplits(data_obj, pos_size, neg_size, data_type=None): 

    unlabel_pos_data = data_obj.p_data[:pos_size]
    unlabel_neg_data = data_obj.n_data[:neg_size]

    return UnlabelData(transform=data_obj.transform, \
                target_transform=data_obj.target_transform, \
                pos_data=unlabel_pos_data, neg_data=unlabel_neg_data, \
                index=np.array(range(pos_size + neg_size)),data_type=data_type)


def get_dataset(data_dir, data_type, net_type, device, alpha, beta, batch_size, year, sentence, ft, clean, gemini, flip, combine, add, seed, llm=None, codex=False):

    p_trainloader=None
    u_trainloader=None
    p_validloader=None
    u_validloader=None
    p_calloader=None
    u_calloader=None
    net=None
    X=None
    Y=None
    
    if data_type=="ArXiv_BERT": 

        years = [2010, 2012, 2014, 2016, 2018, 2020][-3:] if combine else [year]
        print(years)
        # years = [year]
        train_texts, train_labels = [], []
        test_texts, test_labels = [], []
        cal_texts, cal_labels = [], []

        load_fn = read_arxiv_split_add if add else read_arxiv_split2

        for year in years:

            data_path = f'{data_dir}/multillm/double_rewrite/arxiv_{year}_ai_cs._10000_0.2_fronthalf_120b_qwen_v2.parquet'
            # data_path = f'{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen.parquet'

            train_texts_new, train_labels_new = load_fn(data_path, alpha, "train", sentence, True, seed) # should have 15k each
            test_texts_new, test_labels_new = load_fn(data_path, alpha, "val", sentence, True, seed) # should have 5k each
            cal_texts_new, cal_labels_new = read_arxiv_split2(data_path, 0, "val", sentence, inject=False, seed=seed)
            if clean:
                orig_train_len = sum([len(x) for x in train_texts_new])
                train_texts_new = clean_text(train_texts_new)
                new_train_len = sum([len(x) for x in train_texts_new])
                test_texts_new = clean_text(test_texts_new)
                cal_texts_new = clean_text(cal_texts_new)
                print(f"cleaned train text of {orig_train_len - new_train_len} funny chars")

            train_texts, train_labels = train_texts + train_texts_new, train_labels + train_labels_new
            test_texts, test_labels = test_texts + test_texts_new, test_labels + test_labels_new
            cal_texts, cal_labels = cal_texts + cal_texts_new, cal_labels + cal_labels_new

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData(train_texts, train_labels, transform=transform)
        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)
        cal_dataset = IMDbBERTData(cal_texts, cal_labels, transform=transform)

        p_traindata, u_traindata = get_PUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type=data_type)
        p_caldata, u_caldata = get_PUDataSplits1(cal_dataset, data_type=data_type)

        # import pdb; pdb.set_trace()

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8, \
            shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8, \
            shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)
        p_calloader = torch.utils.data.DataLoader(p_caldata, batch_size=128, \
            shuffle=shuffle)
        u_calloader = torch.utils.data.DataLoader(u_caldata, batch_size=128, \
            shuffle=shuffle)
        
        ## Initialize model 
        net = get_model(net_type)
        net = net.to(device)

    elif "llm_type_" in data_type:
        llm = data_type.split("llm_type_")[-1].replace("_", " ")
        if codex:
            data_path = f"{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen_codex.parquet"
        else:
            data_path = f"{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen.parquet" if not gemini else f"{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_gemini_full.parquet"
        # if llm != "all" else f'{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen_v2.parquet'

        train_texts, train_labels = read_arxiv_split_llm(data_path, llm, "train", sentence, alpha, gemini, flip, seed, codex=codex) # should have 15k each
        test_texts, test_labels = read_arxiv_split_llm(data_path, llm, "val", sentence, alpha, gemini, flip, seed, codex=codex) # should have 5k each
        if clean:
            orig_train_len = sum([len(x) for x in train_texts])
            train_texts = clean_text(train_texts)
            new_train_len = sum([len(x) for x in train_texts])
            test_texts = clean_text(test_texts)
            print(f"cleaned train text of {orig_train_len - new_train_len} funny chars")
            
        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData(train_texts, train_labels, transform=transform)
        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        p_traindata, u_traindata = get_PUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8, \
            shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8, \
            shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)
        
        ## Initialize model 
        net = get_model(net_type)
        net = net.to(device)

    elif data_type == "xy":
        llm_col = f"rewrite_{llm}"
        data_path = f"/share/garg/arxiv_kaggle/multillm/data_raw/arxiv_2020_xyz_v2_cs._10000_fronthalf.parquet"
        train_texts, train_labels = read_arxiv_split_xy(data_path, llm, "pu_train", sentence, alpha, gemini, flip, seed, llm_col)
        test_texts, test_labels = read_arxiv_split_xy(data_path, llm, "pu_val", sentence, alpha, gemini, flip, seed, llm_col)
        if clean:
            orig_train_len = sum([len(x) for x in train_texts])
            train_texts = clean_text(train_texts)
            new_train_len = sum([len(x) for x in train_texts])
            test_texts = clean_text(test_texts)
            print(f"cleaned train text of {orig_train_len - new_train_len} funny chars")

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData(train_texts, train_labels, transform=transform)
        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        p_traindata, u_traindata = get_PUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8, \
            shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8, \
            shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)

        ## Initialize model
        net = get_model(net_type)
        net = net.to(device)

    elif data_type == "paramveer":

        data_path = '/share/garg/kkr36/Author-Style-Personalization/data/Human-AI_anon.json'

        train_texts, train_labels = read_paramveer(data_path, "train", ft=ft)
        test_texts, test_labels = read_paramveer(data_path, "val", ft=ft)

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData(train_texts, train_labels, transform=transform)
        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        p_traindata, u_traindata = get_PUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits2(test_dataset, data_type=data_type)
        # import pdb; pdb.set_trace()

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8, \
            shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8, \
            shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)

        ## Initialize model 
        net = get_model(net_type)
        net = net.to(device)

    elif "Arxiv_year" in data_type:
        positive_year, unlabeled_year = data_type.split("_")[-2:]

        train_texts, train_labels = read_arxiv_split_year(data_dir, positive_year, unlabeled_year, alpha=alpha, split="train", sentence=sentence)
        test_texts, test_labels = read_arxiv_split_year(data_dir, positive_year, unlabeled_year, alpha=alpha, split="val", sentence=sentence)
        if clean:
            orig_train_len = sum([len(x) for x in train_texts])
            train_texts = clean_text(train_texts)
            new_train_len = sum([len(x) for x in train_texts])
            test_texts = clean_text(test_texts)
            print(f"cleaned train text of {orig_train_len - new_train_len} funny chars")

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData(train_texts, train_labels, transform=transform)
        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        p_traindata, u_traindata = get_PUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8, \
            shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8, \
            shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)
        
        ## Initialize model 
        net = get_model(net_type)
        net = net.to(device)

    elif data_type == "raid":
        attack = llm
        transform = initialize_bert_transform('distilbert-base-uncased')

        train_texts, train_labels = read_raid_PU(attack, alpha, 'train', seed)
        val_texts,   val_labels   = read_raid_PU(attack, alpha, 'cal',   seed)

        train_dataset = RAIDBERTData(train_texts, train_labels, transform=transform)
        val_dataset   = RAIDBERTData(val_texts,   val_labels,   transform=transform)

        p_traindata, u_traindata = get_PUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits1(val_dataset,   data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8,   shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8,   shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)

        net = get_model(net_type)
        net = net.to(device)

    elif data_type.startswith("raid_"):
        # Distribution-shift variants: data_type = "raid_{shift_col}", llm = "source_val:target_val"
        shift_col = data_type[len("raid_"):]
        source_val, target_val = llm.split(":", 1)
        transform = initialize_bert_transform('distilbert-base-uncased')

        train_texts, train_labels = read_raid_shift_PU(shift_col, source_val, target_val, alpha, 'train', seed)
        val_texts,   val_labels   = read_raid_shift_PU(shift_col, source_val, target_val, alpha, 'cal',   seed)

        train_dataset = RAIDBERTData(train_texts, train_labels, transform=transform)
        val_dataset   = RAIDBERTData(val_texts,   val_labels,   transform=transform)

        p_traindata, u_traindata = get_PUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits1(val_dataset,   data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8,   shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8,   shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)

        net = get_model(net_type)
        net = net.to(device)

    return p_trainloader, u_trainloader, p_validloader, u_validloader, p_calloader, u_calloader, net, X, Y, p_validdata, u_validdata, u_traindata


def get_PNU_dataset(data_dir, data_type, net_type, device, alpha, beta, batch_size, year, sentence, ft, clean, gemini, flip, combine, add, seed, llm=None, n_labeled=0, codex=False):

    p_trainloader = None
    n_trainloader = None
    u_trainloader = None
    p_validloader = None
    u_validloader = None
    p_calloader   = None
    u_calloader   = None
    net = None
    X   = None
    Y   = None

    if data_type == "ArXiv_BERT":
        years = [2010, 2012, 2014, 2016, 2018, 2020][-3:] if combine else [year]
        print(years)
        train_texts, train_labels = [], []
        test_texts,  test_labels  = [], []
        cal_texts,   cal_labels   = [], []

        for year in years:
            data_path = f'{data_dir}/multillm/double_rewrite/arxiv_{year}_ai_cs._10000_0.2_fronthalf_120b_qwen_v2.parquet'

            train_texts_new, train_labels_new = read_arxiv_split2_PNU(data_path, alpha, "train", sentence, True, seed, n_labeled=n_labeled)
            test_texts_new,  test_labels_new  = read_arxiv_split2_PNU(data_path, alpha, "val", sentence, True, seed)
            cal_texts_new,   cal_labels_new   = read_arxiv_split2(data_path, 0, "val", sentence, inject=False, seed=seed)
            if clean:
                train_texts_new = clean_text(train_texts_new)
                test_texts_new  = clean_text(test_texts_new)
                cal_texts_new   = clean_text(cal_texts_new)
            train_texts += train_texts_new;  train_labels += train_labels_new
            test_texts  += test_texts_new;   test_labels  += test_labels_new
            cal_texts   += cal_texts_new;    cal_labels   += cal_labels_new

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData_PNU(train_texts, train_labels, transform=transform)
        test_dataset  = IMDbBERTData(test_texts,  test_labels,  transform=transform)
        cal_dataset   = IMDbBERTData(cal_texts,   cal_labels,   transform=transform)

        p_traindata, n_traindata, u_traindata = get_PNUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type=data_type)
        p_caldata,   u_caldata   = get_PUDataSplits1(cal_dataset,  data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8,   shuffle=shuffle)
        n_trainloader = torch.utils.data.DataLoader(n_traindata, batch_size=8,   shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8,   shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)
        p_calloader   = torch.utils.data.DataLoader(p_caldata,   batch_size=128, shuffle=shuffle)
        u_calloader   = torch.utils.data.DataLoader(u_caldata,   batch_size=128, shuffle=shuffle)

        net = get_model(net_type)
        net = net.to(device)

    elif "llm_type_" in data_type:
        llm_key = data_type.split("llm_type_")[-1].replace("_", " ")
        if codex:
            data_path = f"{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen_codex.parquet"
        else:
            data_path = (
                f"{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen.parquet"
                if not gemini
                else f"{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_gemini_full.parquet"
            )

        train_texts, train_labels = read_arxiv_split_llm_PNU(data_path, llm_key, "train", sentence, alpha, gemini, flip, seed, n_labeled=n_labeled, codex=codex)
        test_texts,  test_labels  = read_arxiv_split_llm_PNU(data_path, llm_key, "val", sentence, alpha, gemini, flip, seed, codex=codex)
        if clean:
            train_texts = clean_text(train_texts)
            test_texts  = clean_text(test_texts)

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData_PNU(train_texts, train_labels, transform=transform)
        test_dataset  = IMDbBERTData(test_texts,  test_labels,  transform=transform)

        p_traindata, n_traindata, u_traindata = get_PNUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8,   shuffle=shuffle)
        n_trainloader = torch.utils.data.DataLoader(n_traindata, batch_size=8,   shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8,   shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)

        net = get_model(net_type)
        net = net.to(device)

    elif data_type == "xy":
        llm_col = f"rewrite_{llm}"
        parquet_suffix = "xyz_v2" if llm == "Z_332" else "xyz"
        data_path = f"/share/garg/arxiv_kaggle/multillm/data_raw/arxiv_2020_{parquet_suffix}_cs._10000_fronthalf.parquet"

        val_split = "val" if llm == "Z_332" else "pu_val"
        train_texts, train_labels = read_arxiv_split_xy_PNU(data_path, llm, "train", sentence, alpha, gemini, flip, seed, llm_col, n_labeled=n_labeled)
        test_texts,  test_labels  = read_arxiv_split_xy_PNU(data_path, llm, val_split, sentence, alpha, gemini, flip, seed, llm_col)
        if clean:
            train_texts = clean_text(train_texts)
            test_texts  = clean_text(test_texts)

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData_PNU(train_texts, train_labels, transform=transform)
        test_dataset  = IMDbBERTData(test_texts,  test_labels,  transform=transform)

        p_traindata, n_traindata, u_traindata = get_PNUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8,   shuffle=shuffle)
        n_trainloader = torch.utils.data.DataLoader(n_traindata, batch_size=8,   shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8,   shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)

        net = get_model(net_type)
        net = net.to(device)

    elif data_type == "raid":
        attack = llm
        transform = initialize_bert_transform('distilbert-base-uncased')

        train_texts, train_labels = read_raid_PNU(attack, alpha, 'train', seed)
        val_texts,   val_labels   = read_raid_PNU(attack, alpha, 'cal',   seed)

        train_dataset = RAIDBERTData_PNU(train_texts, train_labels, transform=transform)
        val_dataset   = RAIDBERTData_PNU(val_texts,   val_labels,   transform=transform)

        p_traindata, n_traindata, u_traindata = get_PNUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, _n_validdata, u_validdata = get_PNUDataSplits1(val_dataset,  data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8,   shuffle=shuffle)
        n_trainloader = torch.utils.data.DataLoader(n_traindata, batch_size=8,   shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8,   shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)

        net = get_model(net_type)
        net = net.to(device)

    elif data_type.startswith("raid_"):
        # Distribution-shift variants: data_type = "raid_{shift_col}", llm = "source_val:target_val"
        shift_col = data_type[len("raid_"):]
        source_val, target_val = llm.split(":", 1)
        transform = initialize_bert_transform('distilbert-base-uncased')

        train_texts, train_labels = read_raid_shift_PNU(shift_col, source_val, target_val, alpha, 'train', seed)
        val_texts,   val_labels   = read_raid_shift_PNU(shift_col, source_val, target_val, alpha, 'cal',   seed)

        train_dataset = RAIDBERTData_PNU(train_texts, train_labels, transform=transform)
        val_dataset   = RAIDBERTData_PNU(val_texts,   val_labels,   transform=transform)

        p_traindata, n_traindata, u_traindata = get_PNUDataSplits1(train_dataset, data_type=data_type)
        p_validdata, _n_validdata, u_validdata = get_PNUDataSplits1(val_dataset,  data_type=data_type)

        X = p_traindata.targets
        Y = u_traindata.targets

        p_trainloader = torch.utils.data.DataLoader(p_traindata, batch_size=8,   shuffle=shuffle)
        n_trainloader = torch.utils.data.DataLoader(n_traindata, batch_size=8,   shuffle=shuffle)
        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8,   shuffle=shuffle)
        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)

        net = get_model(net_type)
        net = net.to(device)

    return p_trainloader, u_trainloader, p_validloader, u_validloader, p_calloader, u_calloader, net, X, Y, p_validdata, u_validdata, u_traindata, n_trainloader


def get_dataset_val2(data_dir, data_type, net_type, device, alpha, beta, batch_size, year, sentence, ft, clean, gemini, flip, combine, add, seed, llm=None, codex=False): # TODO fix
    p_validloader=None
    u_validloader=None
    # import pdb; pdb.set_trace()
    if data_type=="ArXiv_BERT": 
        # val_path = f'{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._20000.parquet'

        # val_path = f'{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen_v2.parquet'

        years = [2010, 2012, 2014, 2016, 2018, 2020][-3:] if combine else [year]
        # years = [year]
        test_texts, test_labels = [], []

        for year in years:
            # val_path = f'{data_dir}/multillm/double_rewrite/arxiv_{year}_ai_cs._10000_0.2_fronthalf_120b_qwen_v2.parquet'
            val_path = f'{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen.parquet'

            test_texts_new, test_labels_new = read_arxiv_split2(val_path, 0, "val", sentence, inject=False, seed=seed)
            # test_texts_new, test_labels_new = read_arxiv_single_double(val_path, "val", sentence, inject=True, seed=seed)

            if clean:
                print("cleaning test set?")
                orig_len = sum([len(x) for x in test_texts_new])
                test_texts_new = clean_text(test_texts_new)
                new_len = sum([len(x) for x in test_texts_new])
                print(f"cleaned test text of {new_len - orig_len} funny chars")
            test_texts, test_labels = test_texts + test_texts_new, test_labels + test_labels_new
        # if sentence:
            # test_sentences, new_test_labels = split_into_sentences(test_texts, test_labels)
            # import pdb; pdb.set_trace()
            # test_texts, test_labels = test_sentences, new_test_labels
        # import pdb; pdb.set_trace()
        # test_texts = [' '.join(text) for text in test_texts]

        transform = initialize_bert_transform('distilbert-base-uncased')

        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)
        # import pdb; pdb.set_trace()

        np_test, nn_test = len(test_dataset.p_data), len(test_dataset.n_data)
        # p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type)
        # assert(np_test == 5000 and nn_test == 5000)
        if not sentence:
            p_validdata, u_validdata = get_PUDataSplits(test_dataset, pos_size=int(np_test - alpha*np_test), alpha=alpha, beta=(1-alpha)/(2-alpha),data_type=data_type)
        else:
            p_validdata, u_validdata = get_PUDataSplits(test_dataset, pos_size=int(np_test - alpha*np_test), alpha=alpha, beta=(np_test / (nn_test + np_test)),data_type=data_type)
        # # import pdb; pdb.set_trace()

        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)
    elif "llm_type_" in data_type:
        llm = data_type.split("llm_type_")[-1].replace("_", " ")
        if codex:
            val_path = f'{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen_codex.parquet'
        else:
            val_path = f'{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen.parquet' if not gemini else f"{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_gemini_full.parquet"

        test_texts, test_labels = read_arxiv_split_llm(val_path, llm, "val", sentence, alpha, gemini, flip, seed, codex=codex)
        if clean:
            print("cleaning test set?")
            orig_len = sum([len(x) for x in test_texts])
            test_texts = clean_text(test_texts)
            new_len = sum([len(x) for x in test_texts])
            print(f"cleaned test text of {new_len - orig_len} funny chars")

        transform = initialize_bert_transform('distilbert-base-uncased')

        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        np_test, nn_test = len(test_dataset.p_data), len(test_dataset.n_data)
        # import pdb; pdb.set_trace()

        p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type)

        # if not sentence:
            # p_validdata, u_validdata = get_PUDataSplits(test_dataset, pos_size=int(np_test - alpha*np_test), alpha=alpha, beta=(1-alpha)/(2-alpha),data_type=data_type)
        # else:
            # p_validdata, u_validdata = get_PUDataSplits(test_dataset, pos_size=int(np_test - alpha*np_test), alpha=alpha, beta=(np_test / (nn_test + np_test)),data_type=data_type)

        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)

    elif data_type == "xy":
        llm_col = f"rewrite_{llm}"
        val_path = f"/share/garg/arxiv_kaggle/multillm/data_raw/arxiv_2020_xyz_v2_cs._10000_fronthalf.parquet"
        # import pdb; pdb.set_trace()
        test_texts, test_labels = read_arxiv_split_xy(val_path, llm, "cal", sentence, alpha, gemini, flip, seed, llm_col)
        if clean:
            print("cleaning test set?")
            orig_len = sum([len(x) for x in test_texts])
            test_texts = clean_text(test_texts)
            new_len = sum([len(x) for x in test_texts])
            print(f"cleaned test text of {new_len - orig_len} funny chars")

        transform = initialize_bert_transform('distilbert-base-uncased')

        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        p_validdata, u_validdata = get_PUDataSplits1(test_dataset, data_type)

        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)

    elif data_type == "paramveer":

        data_path = '/share/garg/kkr36/Author-Style-Personalization/data/Human-AI_anon.json'

        test_texts, test_labels = read_paramveer(data_path, "test", ft=ft)

        transform = initialize_bert_transform('distilbert-base-uncased')

        test_dataset = ParamveerTestData(test_texts, test_labels, transform=transform)

        p_validdata, u_validdata = get_PUDataSplits_paramveer_test(test_dataset, alpha=alpha, data_type=data_type)

        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)

        ## Initialize model 
        net = get_model(net_type)
        net = net.to(device)
    elif "Arxiv_year" in data_type:
        positive_year, unlabeled_year = data_type.split("_")[-2:]
        test_texts, test_labels = read_arxiv_split_year(data_dir, positive_year, unlabeled_year, alpha=alpha, split="val", sentence=sentence)

        if clean:
            print("cleaning test set?")
            orig_len = sum([len(x) for x in test_texts])
            test_texts = clean_text(test_texts)
            new_len = sum([len(x) for x in test_texts])
            print(f"cleaned test text of {new_len - orig_len} funny chars")

        transform = initialize_bert_transform('distilbert-base-uncased')

        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        np_test, nn_test = len(test_dataset.p_data), len(test_dataset.n_data)
        alpha_split = 0
        if not sentence:
            p_validdata, u_validdata = get_PUDataSplits(test_dataset, pos_size=int(np_test - alpha_split*np_test), alpha=alpha_split, beta=(1-alpha_split)/(2-alpha_split),data_type=data_type)
        else:
            p_validdata, u_validdata = get_PUDataSplits(test_dataset, pos_size=int(np_test - alpha_split*np_test), alpha=alpha_split, beta=(np_test / (nn_test + np_test)),data_type=data_type)
        # import pdb; pdb.set_trace()

        p_validloader = torch.utils.data.DataLoader(p_validdata, batch_size=128, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)
        
    return p_validloader, u_validloader, p_validdata, u_validdata    

def get_PN_dataset(data_dir, data_type,net_type, device,  alpha, beta, batch_size, year, sentence, ft, clean, gemini, flip, combine, add, seed, llm=None, codex=False):

    u_trainloader=None
    u_validloader=None
    net=None

    if data_type=="ArXiv_BERT": 
        # train_path = f'{data_dir}/alpha/train/arxiv_tokenized_{year}_cs._2000.parquet'
        # val_path = f'{data_dir}/alpha/val/arxiv_tokenized_{year}_cs._500.parquet'
        years = [2010, 2012, 2014, 2016, 2018, 2020][-3:] if combine else [year]
        # years = [year]
        train_texts, train_labels = [], []
        test_texts, test_labels = [], []

        load_fn = read_arxiv_split_add if add else read_arxiv_split2
        # load_fn = read_arxiv_single_double

        for year in years:
            data_path = f'{data_dir}/multillm/double_rewrite/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen.parquet'

            train_texts_new, train_labels_new = load_fn(data_path, alpha, "train", sentence, True, seed)
            # train_texts_new, train_labels_new = load_fn(data_path, "train", sentence, True, seed)
            test_texts_new, test_labels_new = read_arxiv_split2(data_path, alpha, "val", sentence, inject=True, seed=seed)
            # test_texts_new, test_labels_new = read_arxiv_single_double(data_path, "val", sentence, True, seed)
            if clean:
                orig_train_len = sum([len(x) for x in train_texts_new])
                train_texts_new = clean_text(train_texts_new)
                new_train_len = sum([len(x) for x in train_texts_new])
                test_texts_new = clean_text(test_texts_new)
                print(f"cleaned train text of {orig_train_len - new_train_len} funny chars")
            
            train_texts, train_labels = train_texts + train_texts_new, train_labels + train_labels_new
            test_texts, test_labels = test_texts + test_texts_new, test_labels + test_labels_new

        # if sentence:
        #     train_texts, train_labels = split_into_sentences(train_texts, train_labels)
        #     test_texts, test_labels = split_into_sentences(test_texts, test_labels)
        # import pdb; pdb.set_trace()

        # train_texts, train_labels = read_arxiv_split(train_path)
        # test_texts, test_labels = read_arxiv_split(val_path)
        # train_texts = [' '.join(text) for text in train_texts]
        # test_texts = [' '.join(text) for text in test_texts]

        # import pdb; pdb.set_trace()

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData(train_texts, train_labels, transform=transform)
        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        np_train, nn_train = len(train_dataset.p_data), len(train_dataset.n_data)
        np_test, nn_test = len(test_dataset.p_data), len(test_dataset.n_data)
        
        # u_traindata = get_PUDataSplits2(train_dataset, pos_size=int(np_train*(1-alpha)), alpha=alpha, beta=(1-alpha)/(2-alpha),data_type=data_type)
        # u_validdata = get_PUDataSplits2(test_dataset, pos_size=int(np_test*(1-alpha)), alpha=alpha, beta=(1-alpha)/(2-alpha),data_type=data_type)
        u_traindata = get_PNDataSplits(train_dataset, pos_size = np_train, neg_size = nn_train)
        u_validdata = get_PNDataSplits(test_dataset, pos_size = np_test, neg_size = nn_test)

        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)
        # import pdb; pdb.set_trace()

        ## Initialize model 
        net = get_model(net_type)
        net = net.to(device)

    elif "llm_type_" in data_type:
        llm = data_type.split("llm_type_")[-1].replace("_", " ")
        if codex:
            data_path = f'{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen_codex.parquet'
        else:
            data_path = f'{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_120b_qwen.parquet' if not gemini else f"{data_dir}/multillm/data_raw/arxiv_{year}_ai_cs._10000_fronthalf_gemini_full.parquet"
        # import pdb; pdb.set_trace()
        train_texts, train_labels = read_arxiv_split_llm(data_path, llm, "train", sentence, alpha, gemini, flip, seed, codex=codex)
        test_texts, test_labels = read_arxiv_split_llm(data_path, llm, "val", sentence, alpha, gemini, flip, seed, codex=codex)
        if clean:
            orig_train_len = sum([len(x) for x in train_texts])
            train_texts = clean_text(train_texts)
            new_train_len = sum([len(x) for x in train_texts])
            test_texts = clean_text(test_texts)
            print(f"cleaned train text of {orig_train_len - new_train_len} funny chars")

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData(train_texts, train_labels, transform=transform)
        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        np_train, nn_train = len(train_dataset.p_data), len(train_dataset.n_data)
        np_test, nn_test = len(test_dataset.p_data), len(test_dataset.n_data)

        u_traindata = get_PNDataSplits(train_dataset, pos_size = np_train, neg_size = nn_train)
        u_validdata = get_PNDataSplits(test_dataset, pos_size = np_test, neg_size = nn_test)

        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)

        ## Initialize model 
        net = get_model(net_type)
        net = net.to(device)

    elif data_type == "xy":
        llm_col = f"rewrite_{llm}"
        data_path = f"/share/garg/arxiv_kaggle/multillm/data_raw/arxiv_2020_xyz_v2_cs._10000_fronthalf.parquet"
        train_texts, train_labels = read_arxiv_split_xy(data_path, llm, "pn_train", sentence, alpha, gemini, flip, seed, llm_col)
        test_texts, test_labels = read_arxiv_split_xy(data_path, llm, "cal", sentence, 0, gemini, flip, seed, llm_col)
        if clean:
            orig_train_len = sum([len(x) for x in train_texts])
            train_texts = clean_text(train_texts)
            new_train_len = sum([len(x) for x in train_texts])
            test_texts = clean_text(test_texts)
            print(f"cleaned train text of {orig_train_len - new_train_len} funny chars")

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData(train_texts, train_labels, transform=transform)
        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        np_train, nn_train = len(train_dataset.p_data), len(train_dataset.n_data)
        np_test, nn_test = len(test_dataset.p_data), len(test_dataset.n_data)

        u_traindata = get_PNDataSplits(train_dataset, pos_size=np_train, neg_size=nn_train)
        u_validdata = get_PNDataSplits(test_dataset, pos_size=np_test, neg_size=nn_test)

        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8, shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)

        ## Initialize model
        net = get_model(net_type)
        net = net.to(device)

    elif data_type=="paramveer":
        data_path = '/share/garg/kkr36/Author-Style-Personalization/data/Human-AI_anon.json'

        train_texts, train_labels = read_paramveer(data_path, "train", ft=ft)
        test_texts, test_labels = read_paramveer(data_path, "val", ft=ft)
        # import pdb; pdb.set_trace()

        transform = initialize_bert_transform('distilbert-base-uncased')

        train_dataset = IMDbBERTData(train_texts, train_labels, transform=transform)
        test_dataset = IMDbBERTData(test_texts, test_labels, transform=transform)

        np_train, nn_train = len(train_dataset.p_data), len(train_dataset.n_data)
        np_test, nn_test = len(test_dataset.p_data), len(test_dataset.n_data)
        
        u_traindata = get_PNDataSplits(train_dataset, pos_size = np_train, neg_size = nn_train)
        u_validdata = get_PNDataSplits(train_dataset, pos_size = np_test, neg_size = nn_test)
        # import pdb; pdb.set_trace()

        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8, \
            shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, \
            shuffle=shuffle)

        ## Initialize model
        net = get_model(net_type)
        net = net.to(device)

    elif data_type == "raid":
        attack = llm
        transform = initialize_bert_transform('distilbert-base-uncased')

        train_texts, train_labels = read_raid_PN(attack, 'train', seed)
        test_texts,  test_labels  = read_raid_PN(attack, 'cal',   seed)

        train_dataset = RAIDBERTData(train_texts, train_labels, transform=transform)
        test_dataset  = RAIDBERTData(test_texts,  test_labels,  transform=transform)

        np_train, nn_train = len(train_dataset.p_data), len(train_dataset.n_data)
        np_test,  nn_test  = len(test_dataset.p_data),  len(test_dataset.n_data)

        u_traindata = get_PNDataSplits(train_dataset, pos_size=np_train, neg_size=nn_train)
        u_validdata = get_PNDataSplits(test_dataset,  pos_size=np_test,  neg_size=nn_test)

        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8,   shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)

        net = get_model(net_type)
        net = net.to(device)

    elif data_type.startswith("raid_"):
        # Distribution-shift variants: data_type = "raid_{shift_col}"
        # For PN, llm = "source_val" (only labeled distribution needed)
        shift_col  = data_type[len("raid_"):]
        source_val = llm
        transform  = initialize_bert_transform('distilbert-base-uncased')

        train_texts, train_labels = read_raid_shift_PN(shift_col, source_val, 'train', seed)
        test_texts,  test_labels  = read_raid_shift_PN(shift_col, source_val, 'cal',   seed)

        train_dataset = RAIDBERTData(train_texts, train_labels, transform=transform)
        test_dataset  = RAIDBERTData(test_texts,  test_labels,  transform=transform)

        np_train, nn_train = len(train_dataset.p_data), len(train_dataset.n_data)
        np_test,  nn_test  = len(test_dataset.p_data),  len(test_dataset.n_data)

        u_traindata = get_PNDataSplits(train_dataset, pos_size=np_train, neg_size=nn_train)
        u_validdata = get_PNDataSplits(test_dataset,  pos_size=np_test,  neg_size=nn_test)

        u_trainloader = torch.utils.data.DataLoader(u_traindata, batch_size=8,   shuffle=shuffle)
        u_validloader = torch.utils.data.DataLoader(u_validdata, batch_size=128, shuffle=shuffle)

        net = get_model(net_type)
        net = net.to(device)

    return u_trainloader, u_validloader, net