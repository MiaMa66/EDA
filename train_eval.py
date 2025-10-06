import time
from tqdm import tqdm
import os
import sys
import torch
import torch.nn.functional as F
from torch.optim import Adam
from sklearn.model_selection import StratifiedKFold
from torch_geometric.loader import DataLoader, DenseDataLoader as DenseLoader
from torch.optim.lr_scheduler import _LRScheduler, StepLR

import copy
from my_test import montecarlo
import pandas as pd

class PolyLR(_LRScheduler): # Polynomial learning rate scheduler
    def __init__(self, optimizer, max_iters, power=0.9, last_epoch=-1, min_lr=1e-5):
        self.power = power
        self.max_iters = max_iters
        self.min_lr = min_lr
        super(PolyLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        return [ max( base_lr * ( 1 - self.last_epoch/self.max_iters )**self.power, self.min_lr)
                for base_lr in self.base_lrs]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def node_classification(
    model,
    data,
    args,
    outdir=None,
    use_tqdm=True,
):
    best_acc = 0.
    model.to(device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    data.to(device)
    filename = os.path.join(outdir, 'model.tar')
    filename_monte=os.path.join(outdir, 'model.tar')
    
    #add
     # 定义存储中间层输出的字典和钩子列表
    intermediate_outputs = {}
    layer_inputs = {}
    hooks = []
    
    def get_activation(name):
        """钩子函数，用于捕获中间层输出"""
        def hook(model, input, output):
            intermediate_outputs[name] = output.detach().cpu()
            if isinstance(input[0], torch.Tensor):
              layer_inputs[name] = input[0].detach().cpu()
              print('input[0] is a tensor')
            else:
              layer_inputs[name] = input[0]  # 直接保存原对象，后面再处理
              print('input[0] is not a tensor')
        return hook
    
    # 注册钩子到所有层（或者你可以指定特定层）
    def register_hooks(model, prefix=''):
        for name, layer in model.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            print('full_name',full_name)
            # 为每个层注册前向钩子
            hook = layer.register_forward_hook(get_activation(full_name))
            hooks.append(hook)
            # 递归注册子层
            register_hooks(layer, full_name)
    
    # 注册钩子
    register_hooks(model)
    #stop
    
    if os.path.isfile(filename) and args.evalonly:
        # Dry run is performed during evaluation to avoid loading issues of quantization parameters
        use_tqdm = False
        args.epochs = 1
        args.runs=1
    for run_num in range(args.runs):
        if use_tqdm:
            t = tqdm(total=args.epochs, desc="Run #" + str(run_num+1))
        model.reset_parameters()
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        if args.poly:
            scheduler = PolyLR(optimizer, args.epochs, power=0.9)
        else:
            scheduler = StepLR(optimizer,args.lr_decay_step_size, args.lr_decay_factor)
        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            # 清空中间层数据add
            intermediate_outputs.clear()
            layer_inputs.clear()
            
            out = model(data)
            train_loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
            train_loss.backward()
            optimizer.step()

            train_acc, val_acc, test_acc = test_planetoid(model, data)

            scheduler.step()
            if use_tqdm:
                t.set_postfix(
                    {
                        "Train_Loss": "{:05.3f}".format(train_loss),
                        "Test_Acc": "{:05.3f}".format(test_acc),
                    }
                )
                t.update(1)

            if test_acc > best_acc and not args.evalonly:
                best_acc = test_acc
                # 保存模型前，获取验证集上的中间层输出
                model.eval()
                with torch.no_grad():
                    # 使用验证集获取代表性的中间层输出
                    intermediate_outputs.clear()
                    layer_inputs.clear()
                    _ = model(data)  # 前向传播以捕获中间层数据
                torch.save({
                    'state_dict': model.state_dict(),
                    'best_prec': best_acc,
                    'intermediate_outputs': copy.deepcopy(intermediate_outputs),  # 保存中间层数据
                    'layer_inputs':copy.deepcopy(layer_inputs),
                    'epoch': epoch,
                    'layer_names': list(intermediate_outputs.keys()),  # 保存层名称
                }, filename)        
 #               torch.save({
 #               'state_dict': model.state_dict(),
 #               'best_prec': best_acc,
 #               }, filename)'''

        if torch.cuda.is_available():
            torch.cuda.synchronize()
     # 移除钩子add
    for hook in hooks:
        hook.remove()
        
    if os.path.isfile(filename) and args.evalonly: ##evalonly! so node_classification will always be run whether train or only test!!
        print("Running test on: ", str(filename))
        checkpoint = torch.load(filename)
        print("checkpoint:",checkpoint)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        print(f'model in evalonly:{model}')
        _, _, test_acc = test_planetoid(model, data) # test dataset on data.test_mask
        
        
        # 创建CSV保存目录 - 使用makedirs
        csv_dir = os.path.join(outdir, 'csv_data')
        os.makedirs(csv_dir, exist_ok=True)  # 关键行
        # 如果有保存的中间层数据，可以进行分析
        if 'intermediate_outputs' in checkpoint:
            print("中间层数据分析:")
            for layer_name, output in checkpoint['intermediate_outputs'].items():
                safe_name = layer_name.replace('.', '_') #存储在model里                
                csv_path = os.path.join(csv_dir, f'{safe_name}.csv')      
                tensor_np = output.detach().cpu().numpy()
                df = pd.DataFrame(tensor_np)
                df.to_csv(csv_path, index=False, float_format='%.8f')
                
                print(f"层: {layer_name}")
                print(f"  形状: {output.shape}")
                print(f"  均值: {output.mean().item():.4f}")
                print(f"  标准差: {output.std().item():.4f}")
                print(f"  最大值: {output.max().item():.4f}")
                print(f"  最小值: {output.min().item():.4f}")
                print(f"  outputs: {output}")
          # 分析层输入数据
        if 'layer_inputs' in checkpoint:
            print("\n层输入数据分析:")
            for layer_name, input_tensor in checkpoint['layer_inputs'].items():
                
                safe_name1 = layer_name.replace('.', '_') #存储在model里
                print('layer_inputs tested!')              
                csv_path1 = os.path.join(csv_dir, f'{safe_name1}input.csv')      
                tensor_np1 = input_tensor.detach().cpu().numpy()
                df = pd.DataFrame(tensor_np1)
                df.to_csv(csv_path1, index=False, float_format='%.8f')
                print(f"  层 {layer_name} 输入形状: {input_tensor.shape}")
                print(f"  均值: {input_tensor.mean().item():.4f}")
                print(f"  标准差: {input_tensor.std().item():.4f}")
                
        else:
            print('no layer_inputs in checkpoint')
        # montecarlo
        print('args.epochs',args.epochs)
        montecarlo(model,filename,data,args)
        '''
        # 2. 复制 state_dict，不影响原模型
        perturbed_state_dict = copy.deepcopy(model.state_dict())

        # 3. 对权重做扰动（示例：加上小噪声）
        for key, tensor in perturbed_state_dict.items():
        # 这里只扰动全连接层权重举例，可以按名字筛选
          if 'weight' in key:
            noise = 1.6e-11 * torch.randn_like(tensor)  # 扰动幅度可调
            perturbed_state_dict[key] = tensor + noise

        # 4. 先备份原模型参数
        original_state_dict = copy.deepcopy(model.state_dict())

        # 5. 加载扰动后的 state_dict 进行预测
        model.load_state_dict(perturbed_state_dict, strict=True)
        _, _, test_acc_perturbed = test_planetoid(model, data)
        print(f'Test accuracy after perturbation: {test_acc_perturbed}')

        # 6. 恢复原模型权重
        model.load_state_dict(original_state_dict, strict=True)
        _, _, test_acc1 = test_planetoid(model, data)
        if test_acc1==test_acc:
          print('test_acc_recover==test_acc')
        else:
          print(f'test_acc_recover!=test_acc,and it = {test_acc_recover}')
        '''
        return test_acc

    return best_acc


@torch.no_grad()
def test_planetoid(model, data):
    model.eval()
    pred = model(data).argmax(dim=-1)

    accs = []
    for mask in [data.train_mask, data.val_mask, data.test_mask]:
        accs.append(int((pred[mask] == data.y[mask]).sum()) / int(mask.sum()))
    return accs

def graph_classification(
    dataset,
    model,
    args,
    folds,
    use_tqdm=True,
    outdir=None,
    load_pretrained=True,
):
    best_acc = 0.0
    filename = os.path.join(outdir, 'model.tar')
    if os.path.isfile(filename) and args.evalonly:
        # Dry run is performed during evaluation to avoid loading issues of quantization parameters
        use_tqdm = False
        args.epochs = 1
        args.runs=1

    for fold, (train_idx, test_idx, val_idx) in enumerate(zip(*k_fold(dataset, folds))):

        train_dataset = dataset[train_idx]
        test_dataset = dataset[test_idx]
        val_dataset = dataset[val_idx]

        if "adj" in train_dataset[0]:
            train_loader = DenseLoader(train_dataset, args.batch_size, shuffle=True)
            val_loader = DenseLoader(val_dataset, args.batch_size, shuffle=False)
            test_loader = DenseLoader(test_dataset, args.batch_size, shuffle=False)
        else:
            train_loader = DataLoader(train_dataset, args.batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, args.batch_size, shuffle=False)
            test_loader = DataLoader(test_dataset, args.batch_size, shuffle=False)

        model.to(device).reset_parameters()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        for run_num in range(args.runs):
            model.reset_parameters()
            optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
            if args.poly:
                scheduler = PolyLR(optimizer, args.epochs, power=0.9)
            else:
                scheduler = StepLR(optimizer,args.lr_decay_step_size, args.lr_decay_factor)
            if use_tqdm:
                t = tqdm(total=args.epochs, desc="Run #" + str(run_num+1))
            for epoch in range(1, args.epochs + 1):
                train_loss = train(model, optimizer, train_loader)
                epoch_acc = eval_acc(model, test_loader)

                scheduler.step()

                if epoch_acc > best_acc and not args.evalonly:
                    best_acc = epoch_acc
                    torch.save({
                        'state_dict': model.state_dict(),
                        'best_prec': best_acc,
                        }, os.path.join(filename))

                if use_tqdm:
                    t.set_postfix(
                        {
                            "Train_Loss": "{:05.3f}".format(train_loss),
                            "Val_Acc": "{:05.3f}".format(epoch_acc),
                        }
                    )
                    t.update(1)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        break
        # accuracy of graph classification on used datasets is usually performed with K-fold cross validation, but in this experiments
        # datasets need to be deterministic, thus after seeded fold generation only first fold is used which fixates training and test data


    if os.path.isfile(filename) and args.evalonly:
        print("Running test on: ", str(filename))
        checkpoint = torch.load(filename)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        best_acc = eval_acc(model, test_loader)

    return best_acc


def k_fold(dataset, folds):
    skf = StratifiedKFold(folds, shuffle=True, random_state=2022)

    test_indices, train_indices = [], []
    for _, idx in skf.split(torch.zeros(len(dataset)), dataset.data.y):
        test_indices.append(torch.from_numpy(idx))

    val_indices = [test_indices[i - 1] for i in range(folds)]

    for i in range(folds):
        train_mask = torch.ones(len(dataset), dtype=torch.bool)
        train_mask[test_indices[i]] = 0
        train_mask[val_indices[i]] = 0
        train_indices.append(train_mask.nonzero().view(-1))

    return train_indices, test_indices, val_indices


def num_graphs(data):
    if data.batch is not None:
        return data.num_graphs
    else:
        return data.x.size(0)


def train(model, optimizer, loader):
    model.train()

    total_loss = 0
    for data in loader:
        optimizer.zero_grad()
        data = data.to(device)
        out = model(data)
        loss = F.nll_loss(out, data.y.view(-1))
        loss.backward()
        total_loss += loss.item() * num_graphs(data)
        optimizer.step()
    return total_loss / len(loader.dataset)

@torch.no_grad()
def eval_acc(model, loader):
    model.eval()

    correct = 0
    for data in loader:
        data = data.to(device)
        pred = model(data).max(1)[1]
        correct += pred.eq(data.y.view(-1)).sum().item()
    return correct / len(loader.dataset)
