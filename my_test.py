import torch
import copy
#from train_eval import test_planetoid
import os
import pandas as pd
def test_planetoid(model, data):
    model.eval()
    pred = model(data).argmax(dim=-1)

    accs = []
    for mask in [data.train_mask, data.val_mask, data.test_mask]:
        accs.append(int((pred[mask] == data.y[mask]).sum()) / int(mask.sum()))
    return accs
    
def montecarlo (model,model_path,data,args):
    # 假设文件名为 model.tar
    model_path = 'models/Cora/GAT/INT8/model.tar'
    if args.qbits == 32:
      qtype = "FP32"
    else:
      qtype = args.qtype + str(args.qbits)
      
    if args.trainapx > 0:#近似计算暂不考虑修改hidden
      outdir = os.path.join("models", args.dataset, args.net, qtype, 'apx'+str(args.trainapx))
    if not args.evalonly:
        args.apx = args.trainapx
    else:
      outdir = os.path.join("models", args.dataset, args.net, qtype, 'hidden'+str(args.hidden),'epochs'+str(args.epochs))#add hidden-customed folder 
    # 加载模型状态字典
    try:
        checkpoint = torch.load(model_path)
        print("文件已成功加载为 PyTorch loaded_model。")
        print("loaded_model 的键为：", checkpoint.keys())
        print('directly print',checkpoint)
    except Exception as e:
        print(f"加载失败。错误: {e}")
    # 这将返回一个字典，包含 'state_dict' 和 'best_prec'
    state_dict = checkpoint['state_dict']
    state_dict1 = copy.deepcopy(checkpoint['state_dict'])
    noise_state_dict = checkpoint['state_dict']
    noise_state_dict1 = copy.deepcopy(checkpoint['state_dict'])    
    original_state_dict= copy.deepcopy(checkpoint['state_dict'])#备份
    # 定义 8-bit 量化的范围
    num_bits=8
    qmin = -(2.0 ** (num_bits - 1))
    qmax = qmin + 2.0 ** num_bits - 1
    #qmin, qmax = -128, 127
    
    # 定义需要量化的层和对应的量化参数键名
    quantization_map = {
        'conv1.weight': 'conv1.layer_quantizers.weights',
    #    'conv1.att': 'conv1.layer_quantizers.attention',
        'conv2.weight': 'conv2.layer_quantizers.weights',
    #    'conv2.att': 'conv2.layer_quantizers.attention'
    }
    
    # 创建一个新字典来存储量化后的张量
    quantized_tensors = {}
    
    # 2. 遍历并执行量化
    for tensor_key, q_key_prefix in quantization_map.items():
        if tensor_key in state_dict and f'{q_key_prefix}.min_val' in state_dict and f'{q_key_prefix}.max_val' in state_dict:
            # 获取浮点数张量和量化参数
            float_tensor = state_dict[tensor_key]
            
            #print&save
            csv_dir = os.path.join(outdir, 'csv_data')
            os.makedirs(csv_dir, exist_ok=True)  # 关键行
            csv_path1 = os.path.join(csv_dir, f'{tensor_key}.csv')      
            tensor_np1 = float_tensor.detach().cpu().numpy()
            df = pd.DataFrame(tensor_np1)
            df.to_csv(csv_path1, index=False, float_format='%.8f')
            print(f"  均值: {float_tensor.mean().item():.4f}")
            print(f"  标准差: {float_tensor.std().item():.4f}")
            
            print(f'float_tensor{tensor_key}.shape:{float_tensor.shape}')
            min_val = state_dict[f'{q_key_prefix}.min_val']
            max_val = state_dict[f'{q_key_prefix}.max_val']
            max1=float_tensor.max()
            min1=float_tensor.min()
            print(f'max_val={max_val},min_val={min_val},max1={max1},min1={min1}')
            if max_val==max1 and min_val==min1:
                print('max_val=max1&&min_val=min1')
                
            # 计算 scale 和 zero point，并进行非对称量化
            scale = (max_val - min_val) / (qmax - qmin)
            zero_point = qmin - min_val / scale
            scale1= (max1 - min1) / (qmax - qmin)
            zero_point1 = qmin - min1 / scale1
            print(f'float_tensor{tensor_key}.scale:{scale},zero_point:{zero_point}')
            print(f'float_tensor{tensor_key}.scale1:{scale1},zero_point1:{zero_point1}') #发现zero_point1更接近0       
            extra=float_tensor-torch.round(float_tensor / scale)*scale
            clamped_tensor = torch.clamp(float_tensor, min_val, max_val)
            extra1=clamped_tensor-torch.round(clamped_tensor / scale1)*scale1
            print(f'float_tensor{tensor_key}.extra:{extra}')#直接scale的extra
            print(f'float_tensor{tensor_key}.extra1:{extra1}')#先clamp再scale的extra
            
            # 量化并转换数据类型为 int8
            quantized_tensor = torch.round(float_tensor / scale + zero_point)
            print(f'quantized_tensor before clamp:{quantized_tensor}')
            quantized_tensor = torch.clamp(quantized_tensor, qmin, qmax).to(torch.int8)
            print(f'quantized_tensor after clamp:{quantized_tensor}')
            
            quantized_tensor1 = torch.round(clamped_tensor / scale1+ zero_point1) 
            print(f'quantized_tensor1 before clamp:{quantized_tensor1}')
            quantized_tensor1 = torch.clamp(quantized_tensor1, qmin, qmax).to(torch.int8)
            print(f'quantized_tensor1 after clamp:{quantized_tensor1}')
            
            # 统计每个数的二进制里 1 的数量（即 bitcount）
            uquantized_tensor=abs(quantized_tensor)
            device = uquantized_tensor.device  # 获取 uquantized_tensor 的设备
            
               # 拆成 4 个 2-bit 小块
            two_bit_chunks = torch.stack([
                (uquantized_tensor >> 0) & 0b11,
                (uquantized_tensor >> 2) & 0b11,
                (uquantized_tensor >> 4) & 0b11,
                (uquantized_tensor >> 6) & 0b11,
            ], dim=-1)  # shape = (*tensor.shape, 4)
        
            # 统计每个小块 0/1/2/3 的数量
            counts = []
            for i in range(4):
                counts.append(torch.bincount(two_bit_chunks[..., i].flatten(), minlength=4))
        
            # sum 4 个小块的统计结果
            total_counts = sum(counts)        
            print(f'tensor([num_0, num_1, num_2, num_3], device=tensor.device):{total_counts}')  # tensor([num_0, num_1, num_2, num_3], device=tensor.device)
            '''num_ones = torch.bitwise_and(
                uquantized_tensor.unsqueeze(-1),
                1 << torch.arange(8, device=device)  # 放到同一设备
            ).ne(0).sum().item()
           # num_ones = torch.bitwise_and(uquantized_tensor.unsqueeze(-1), 1 << torch.arange(8)).ne(0).sum().item()            
            # 总 bit 数
            total_bits = uquantized_tensor.numel() * 8            
            # 0 的数量 = 总bit - 1的数量
            num_zeros = total_bits - num_ones
            print("Tensor:", uquantized_tensor)
            print("总比特数:", total_bits)
            print("1 的比特数:", num_ones)
            print("0 的比特数:", num_zeros)'''
            
            #将model量化值加扰并dequantize,传入classification函数中进行预测
            quantized_tensor = quantized_tensor.float()
            noise = 1.6e-11 * torch.randn_like(quantized_tensor)  # 扰动幅度可调
            noised_quantized_tensor = quantized_tensor + noise
            print(f'noised_quantized_tensor:{noised_quantized_tensor}')
            noised_dequantized_tensor=(noised_quantized_tensor-zero_point)*scale
            noise_state_dict[tensor_key]=noised_dequantized_tensor
            
            quantized_tensor1 = quantized_tensor1.float()
            noise1 = 1.6e-11 * torch.randn_like(quantized_tensor1)  # 扰动幅度可调
            noised_quantized_tensor1 = quantized_tensor1 + noise1
            print(f'noised_quantized_tensor1:{noised_quantized_tensor1}')
            noised_dequantized_tensor1=(noised_quantized_tensor1-zero_point1)*scale1
            noise_state_dict1[tensor_key]=noised_dequantized_tensor1     
            
            #不加扰仅考虑量化影响
            dequantized_tensor=(quantized_tensor-zero_point)*scale
            state_dict[tensor_key]=dequantized_tensor

            dequantized_tensor1=(quantized_tensor1-zero_point1)*scale1
            state_dict1[tensor_key]=dequantized_tensor1                          
            # 存储结果
            #quantized_tensors[tensor_key] = quantized_tensor
        else:
            print(f"警告: 找不到 {tensor_key} 或其量化参数，跳过此张量。")
            
    model.load_state_dict(noise_state_dict, strict=True)
    _, _, test_acc_perturbed = test_planetoid(model, data)
    print(f'Test accuracy after perturbation: {test_acc_perturbed}')
    model.load_state_dict(noise_state_dict1, strict=True)
    _, _, test_acc_perturbed1 = test_planetoid(model, data)
    print(f'Test accuracy after perturbation1: {test_acc_perturbed1}') 

    model.load_state_dict(state_dict, strict=True)
    _, _, test_acc_quantized = test_planetoid(model, data)
    print(f'Test accuracy after quantized: {test_acc_quantized}')
    model.load_state_dict(state_dict1, strict=True)
    _, _, test_acc_quantized1 = test_planetoid(model, data)
    print(f'Test accuracy after quantized1: {test_acc_quantized1}')    
    
    '''
    # 打印量化结果
    for key, value in quantized_tensors.items():
        print(f"\n量化后的 {key}:")
        print(value)
    '''
    return