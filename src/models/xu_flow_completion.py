# 役割: Xuらの公式DFC-Netを、RAFTの隣接フローと欠損マスクに接続する。
"""公式ResNet50構造・重みを使用する。RAFTへの置換と入力サイズはSST向け変更。"""
import hashlib
import importlib.util
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def _official_module(relative, name):
    # 公式models/__init__.pyは不要なFlowNet2拡張も読み込むため、必要なファイルだけ直接読み込む。
    spec = importlib.util.spec_from_file_location(name, ROOT/'third_party/DeepFlowInpainting'/relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Flow_Branch_Multi = _official_module('models/resnet_models.py', '_xu_resnet').Flow_Branch_Multi
regionfill = _official_module('utils/region_fill.py', '_xu_regionfill').regionfill


def resize_flow(flow, size):
    """空間補間と同時に、横・縦の移動画素数を新しい格子サイズへ変換する。"""
    h,w=flow.shape[-2:]
    result=cv2.resize(flow.transpose(1,2,0), (size[1],size[0]), interpolation=cv2.INTER_LINEAR).transpose(2,0,1)
    result[0]*=size[1]/w;result[1]*=size[0]/h
    return result.astype(np.float32)


def resized_holes(holes,size):
    """欠損フローからの混入を避けるため、縮小時は少しでも欠損を含む格子を欠損扱い。"""
    return cv2.resize(holes.astype(np.float32),(size[1],size[0]),interpolation=cv2.INTER_AREA)>0


def initialize_flow(flow, holes):
    """公式のラプラス補間で欠損を初期化する。全欠損には境界がないためゼロで開始。"""
    clean=np.where(holes[None],0,flow).astype(np.float32)
    if holes.all(): return clean
    if not holes.any(): return clean
    # 公式データローダーと同様、半解像度で初期補間してから戻す。
    size=(max(2,flow.shape[1]//2),max(2,flow.shape[2]//2))
    small=resize_flow(clean,size);missing=resized_holes(holes,size)
    if missing.all():
        # 縮小で既知画素が消えた場合は元解像度で解く。
        return np.stack([regionfill(c,holes) for c in clean]).astype(np.float32)
    filled=np.stack([regionfill(c,missing) for c in small]).astype(np.float32)
    return np.where(holes[None],resize_flow(filled,flow.shape[-2:]),clean)


def context_tensor(flows, holes, index):
    """公式の11組×(dx,dy,mask)の順に並べる。端は公式と同じ端値反復。"""
    ids=np.clip(np.arange(index-5,index+6),0,len(flows)-1)
    return np.concatenate([np.concatenate([flows[i],holes[i][None].astype(np.float32)],axis=0)
                           for i in ids],axis=0).astype(np.float32)


class XuFlowCompletion(torch.nn.Module):
    """重みの不一致を許さず、第1段階と指定された精緻化段階だけを実行する。"""
    def __init__(self, checkpoints, device='cpu', *, load_pretrained=True, verbose=True):
        super().__init__()
        if not 1<=len(checkpoints)<=3: raise ValueError('重みは1〜3段階を指定してください')
        self.models=torch.nn.ModuleList();self.provenance=[];self.verbose=verbose
        for i,p in enumerate(checkpoints):
            p=Path(p).expanduser()
            if not p.is_absolute():p=ROOT/p
            model=Flow_Branch_Multi(input_chanels=33 if i==0 else 66,NoLabels=2 if i==0 else 4)
            if load_pretrained:
                if not p.is_file(): raise FileNotFoundError(f'{p}: python3 -m data_tools.download_dfc_weights を実行してください')
                state=torch.load(p,map_location='cpu',weights_only=True)
                state=state.get('model',state)
                state={k.removeprefix('module.'):v for k,v in state.items()}
                model.load_state_dict(state,strict=True)
                self.provenance.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            model.to(device)
            # 公式train()は戻り値を返さないためeval()を連結しない。
            model.eval()
            model.requires_grad_(False)
            self.models.append(model)

    def train(self, mode=True):
        # GANの学習中もDFCの重みと正規化統計を固定する。
        super().train(False)
        return self

    def complete(self, forward, backward, holes_forward, holes_backward):
        """[N,2,H,W]の隣接往復フローを補完し、既知画素を最終出力でも保持する。"""
        if forward.shape!=backward.shape or forward.ndim!=4 or forward.shape[1]!=2:
            raise ValueError('往復フローは同形の[N,2,H,W]が必要です')
        if holes_forward.shape!=forward[:,0].shape or holes_backward.shape!=holes_forward.shape:
            raise ValueError('欠損マスクとフローの形状が不一致です')
        if not np.isfinite(forward).all() or not np.isfinite(backward).all():
            raise ValueError('フローに非有限値があります')
        original_shape=forward.shape[-2:]
        current=[forward.copy(),backward.copy()];holes=[holes_forward,holes_backward]
        stage_sizes=[]
        for stage,model in enumerate(self.models):
            factor=[.5,2/3,1][stage]
            size=tuple(max(8,int(round(n*factor/4))*4) for n in original_shape)
            stage_sizes.append(list(size))
            scaled=[np.stack([resize_flow(f,size) for f in direction]) for direction in current]
            missing=[np.stack([resized_holes(m,size) for m in direction]) for direction in holes]
            if stage==0:
                scaled=[np.stack([initialize_flow(f,m) for f,m in zip(fs,ms)]) for fs,ms in zip(scaled,missing)]
            outputs=[[],[]]
            for i in range(len(forward)):
                if stage==0:
                    for d in range(2):
                        inp=context_tensor(scaled[d],missing[d],i)
                        with torch.no_grad():
                            pred=model(torch.from_numpy(inp)[None].to(next(model.parameters()).device))[0].cpu().numpy()
                        outputs[d].append(np.where(missing[d][i][None],pred,scaled[d][i]))
                else:
                    inp=np.concatenate([context_tensor(scaled[d],missing[d],i) for d in range(2)])
                    with torch.no_grad():
                        pred=model(torch.from_numpy(inp)[None].to(next(model.parameters()).device))[0].cpu().numpy()
                    for d in range(2):
                        outputs[d].append(np.where(missing[d][i][None],pred[d*2:d*2+2],scaled[d][i]))
            current=[np.stack(v) for v in outputs]
            if self.verbose: print(f'DFC段階{stage+1}/{len(self.models)} 完了: size={size}',flush=True)
        completed=[np.stack([resize_flow(f,original_shape) for f in d]) for d in current]
        for d,raw in enumerate((forward,backward)):
            completed[d]=np.where(holes[d][:,None],completed[d],raw)
            if not np.isfinite(completed[d]).all(): raise ValueError('補完フローに非有限値があります')
        return completed[0],completed[1],stage_sizes
