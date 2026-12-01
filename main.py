import argparse, json, time, random, gc, os, subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from PIL import Image
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
CLASSES = ['avion','auto','ave','gato','ciervo','perro','rana','caballo','barco','camion']
RUNS = [(f'E{i+1:02}', name, pretrained, False) for i,(pretrained,name) in enumerate((p,n) for p in (False,True) for n in ('mobilenet','vgg','convnext'))] + [('E07','convnext',False,True)]

def build(name, pretrained=False, modified=False):
    if name == 'mobilenet':
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features,10)
    elif name == 'vgg':
        m = models.vgg11(weights=models.VGG11_Weights.DEFAULT if pretrained else None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features,10)
    else:
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features,10)
        if modified:
            old = m.features[1][0].block[0]
            m.features[1][0].block[0] = nn.Conv2d(old.in_channels,old.out_channels,3,padding=1,groups=old.groups)
    return m

def seed():
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def transform(size, train=False):
    t = [transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip()] if train else []
    return transforms.Compose(t+[transforms.Resize((size,size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def loaders(a):
    train = datasets.CIFAR10('data',train=True,download=True,transform=transform(a.size,True))
    val = datasets.CIFAR10('data',train=True,download=False,transform=transform(a.size))
    test = datasets.CIFAR10('data',train=False,download=True,transform=transform(a.size))
    rng=np.random.default_rng(42); tr=[]; va=[]
    for c in range(10):
        idx=np.flatnonzero(np.array(train.targets)==c); rng.shuffle(idx); va.extend(idx[:100]); tr.extend(idx[100:600])
    def dl(ds,shuffle=False):
        return DataLoader(ds,batch_size=a.batch,shuffle=shuffle,num_workers=a.workers,pin_memory=a.device=='cuda',generator=torch.Generator().manual_seed(42))
    test_idx=[];
    for c in range(10): test_idx.extend(np.flatnonzero(np.array(test.targets)==c)[:100])
    return dl(Subset(train,tr),True),dl(Subset(val,va)),dl(Subset(test,test_idx)),dl(Subset(val,tr))

def epoch(model,loader,device,opt=None,scaler=None):
    model.train(opt is not None); loss=0.; count=0; correct=0; ys=[]; preds=[]; peak=0
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        if opt is not None: opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(opt is not None),torch.autocast(device_type=device,enabled=device=='cuda'):
            z=model(x); l=nn.functional.cross_entropy(z,y)
        if opt is not None:
            scaler.scale(l).backward(); scaler.step(opt); scaler.update()
        p=z.argmax(1); loss+=l.item()*len(y); count+=len(y); correct+=(p==y).sum().item()
        ys.extend(y.cpu().tolist()); preds.extend(p.cpu().tolist()); peak=max(peak,psutil.Process().memory_info().rss)
    return loss/count,correct/count,ys,preds,peak

def sync(device):
    if device=='cuda': torch.cuda.synchronize()

def run(spec,a):
    rid,name,pre,mod=spec; seed(); tr,va,te,tr_eval=loaders(a); m=build(name,pre,mod).to(a.device)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr_transfer if pre else a.lr)
    scaler=torch.amp.GradScaler('cuda',enabled=a.device=='cuda')
    out=Path('results')/rid; out.mkdir(parents=True,exist_ok=True)
    ck=Path('checkpoints')/(rid+'.pth'); history=[]; best=-1; total=0.; ram=0; vram=0
    for i in range(a.epochs):
        if a.device=='cuda': torch.cuda.reset_peak_memory_stats()
        sync(a.device); start=time.perf_counter(); tl,ta,_,_,r=epoch(m,tr,a.device,opt,scaler); sync(a.device); total+=time.perf_counter()-start
        vl,vacc,_,_,r2=epoch(m,va,a.device); ram=max(ram,r,r2)
        if a.device=='cuda': vram=max(vram,torch.cuda.max_memory_allocated())
        history.append({'epoch':i+1,'train_loss':tl,'train_accuracy':ta,'val_loss':vl,'val_accuracy':vacc})
        (out/'history.json').write_text(json.dumps(history,indent=2))
        print(f'{rid} {i+1}/{a.epochs} train={ta:.4f} val={vacc:.4f} loss={tl:.4f}',flush=True)
        if vacc>best:
            best=vacc; torch.save({'state':m.state_dict(),'name':name,'modified':mod,'size':a.size,'epoch':i+1},ck)
    saved=torch.load(ck,map_location=a.device,weights_only=True); m.load_state_dict(saved['state']); del saved
    _,ta,_,_,_=epoch(m,tr_eval,a.device); _,acc,y,p,_=epoch(m,te,a.device)
    precision,recall,f1,_=precision_recall_fscore_support(y,p,labels=list(range(10)),average='macro',zero_division=0)
    m.eval(); x=torch.randn(1,3,a.size,a.size,device=a.device)
    with torch.inference_mode():
        for _ in range(20): m(x)
        sync(a.device); start=time.perf_counter()
        for _ in range(100): m(x)
        sync(a.device); latency=(time.perf_counter()-start)*10
    metrics=dict(id=rid,architecture=name,pretrained=pre,modified=mod,parameters=sum(p.numel() for p in m.parameters()),layers=sum(isinstance(l,(nn.Conv2d,nn.Linear)) for l in m.modules()),train_accuracy=ta,val_accuracy=best,test_accuracy=acc,precision=precision,recall=recall,f1=f1,training_seconds=total,inference_ms=latency,ram_mib=ram/2**20,vram_mib=vram/2**20 if a.device=='cuda' else None,epochs=a.epochs,batch=a.batch,size=a.size,device=a.device,hardware=torch.cuda.get_device_name() if a.device=='cuda' else str(os.environ.get('PROCESSOR_IDENTIFIER','CPU')),lr=a.lr_transfer if pre else a.lr)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
    for key,label in [('accuracy','Exactitud'),('loss','Perdida')]:
        fig,ax=plt.subplots(); ax.plot([h['epoch'] for h in history],[h['train_'+key] for h in history],label='Entrenamiento'); ax.plot([h['epoch'] for h in history],[h['val_'+key] for h in history],label='Validacion'); ax.set(xlabel='Epoca',ylabel=label,title=rid+' - '+label); ax.legend(); fig.tight_layout(); fig.savefig(out/(key+'.png'),dpi=160); plt.close(fig)
    cm=confusion_matrix(y,p,labels=list(range(10))); np.save(out/'confusion.npy',cm)
    fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(10),CLASSES,rotation=45,ha='right'); ax.set_yticks(range(10),CLASSES); ax.set(xlabel='Prediccion',ylabel='Real',title=rid+' - Matriz de confusion'); fig.colorbar(im,ax=ax)
    for i in range(10):
        for j in range(10): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=160); plt.close(fig)
    del m,opt,scaler; gc.collect(); torch.cuda.empty_cache()

def compare():
    import csv
    rows=[json.loads(p.read_text()) for p in sorted(Path('results').glob('E*/metrics.json'))]
    if not rows: print('No hay resultados entrenados.'); return
    with open('results/comparison.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for key in ['test_accuracy','precision','recall','f1','training_seconds','inference_ms','parameters','ram_mib','vram_mib']:
        valid=[r for r in rows if r[key] is not None]
        if not valid: continue
        fig,ax=plt.subplots(); ax.bar([r['id'] for r in valid],[r[key] for r in valid]); ax.set_title(key); fig.tight_layout(); fig.savefig('results/'+key+'.png',dpi=160); plt.close(fig)
    print("Comparacion guardada en results/comparison.csv")

def predict(rid,path,device):
    s=torch.load(Path('checkpoints')/(rid+'.pth'),map_location=device,weights_only=True); m=build(s['name'],False,s['modified']).to(device); m.load_state_dict(s['state']); m.eval()
    with torch.inference_mode(): p=m(transform(s['size'])(Image.open(path).convert('RGB')).unsqueeze(0).to(device)).softmax(1)[0]
    for v,i in zip(*p.topk(3)): print(CLASSES[i.item()],f'{v.item():.2%}')

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',nargs='?',default='menu',choices=['menu','train','compare','predict','check']); p.add_argument('--run',default='all'); p.add_argument('--image'); p.add_argument('--epochs',type=int,default=2); p.add_argument('--batch',type=int,default=32); p.add_argument('--size',type=int,default=64); p.add_argument('--workers',type=int,default=0); p.add_argument('--lr',type=float,default=.001); p.add_argument('--lr-transfer',type=float,default=.0001); p.add_argument('--device',choices=['cuda','cpu'],default='cuda'); a=p.parse_args()
    if a.action=='check': print('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available()); print(torch.cuda.get_device_properties(0) if torch.cuda.is_available() else 'GPU CUDA no disponible'); return
    if a.action=='compare': compare(); return
    if a.device=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA no disponible. Ejecuta python main.py check o instala PyTorch CUDA.')
    if a.action=='menu':
        while True:
            print('\nCNN COMPARATIVE LAB\n1. Entrenar todos\n2. Entrenar experimento E01-E07\n3. Comparar y generar informe\n4. Clasificar imagen\n0. Salir'); choice=input('Opcion: ')
            if choice=='0': return
            if choice=='1':
                for spec in RUNS: run(spec,a)
                compare()
            elif choice=='2':
                rid=input('ID: ').upper(); selected=[s for s in RUNS if s[0]==rid]
                if selected: run(selected[0],a)
            elif choice=='3': compare()
            elif choice=='4': predict(input('ID: ').upper(),input('Ruta: ').strip('"'),a.device)
    elif a.action=='predict': predict(a.run,a.image,a.device)
    else:
        selected=[s for s in RUNS if a.run=='all' or s[0]==a.run.upper()]
        if not selected: p.error('ID invalido')
        for spec in selected: run(spec,a)
        compare()

if __name__=='__main__': main()
