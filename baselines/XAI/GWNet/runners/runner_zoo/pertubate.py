import sys
import os
from easytorch.device import to_device
import torch
import networkx as nx
import torch.nn.functional as F
import torch.nn as nn

from captum.attr import DeepLift, GradientShap, Lime, DeepLiftShap
import shap

from abc import ABC, abstractmethod

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))) 
# import util


class Pertubation(ABC):
    @abstractmethod
    def __init__(self, device, eps=1.0e-7):
        self.mask_tensor = None
        self.device = device
        self.eps = eps
    
    @abstractmethod
    def apply(self, X, mask_tensor):
        if X is None or mask_tensor is None:
            raise NameError("The mask_tensor should be fitted before or while calling the apply() method")


class FadeMovingAverage(Pertubation):
    def __init__(self, device, eps=1.0e-7,alpha_init=0.9):
        super().__init__(device, eps)
        self.alpha = torch.tensor(alpha_init, requires_grad=True, device=device)
    
    def apply(self, X, mask_tensor):
        '''
        X: [batch_size, channels, num_nodes, time_steps]
        mask_tensor: [batch_size, channels, num_nodes, time_steps]
        '''
        super().apply(X, mask_tensor)
        # average time_steps
        moving_average = torch.mean(X, dim=-1).to(self.device)
        moving_average = torch.unsqueeze(moving_average, -1)
        moving_average_tilted = moving_average.repeat(1, 1, 1, X.size(-1))
        X_pert = mask_tensor * X + (1 - mask_tensor) * moving_average_tilted
        return X_pert
    
    def optimize_step(self, optimizer, clip=None):
        optimizer.zero_grad()
        self.alpha.backward()
        optimizer.step()
        if clip is not None:
            if isinstance(clip, (tuple, list)):
                self.alpha.data.clamp_(min=clip[0], max=clip[1])


class GaussianBlur():
    """This class allows to create and apply 'Gaussian blur' perturbations on inputs based on masks.

    Attributes:
        mask_tensor (torch.tensor): The mask tensor than indicates the intensity of the perturbation
            to be applied at each input entry.
        eps (float): Small number used for numerical stability.
        device: Device on which the tensor operations are executed.
        sigma_max (float): Maximal width for the Gaussian blur.
    """
    def __init__(self, device, mean=0.0, std=1.0):
        self.mean = mean
        self.std = std
        self.device = device
        
    def apply(self, X, saliency):
        tensor = torch.empty(*X.shape, device=self.device)
        tensor.normal_(self.mean, self.std)
        # here we consider important nodes to have saliency score = 0 (no pertubation)
        X_perturbed = saliency * tensor + (1 - saliency) * X
        # X_perturbed.to(self.device)
        return X_perturbed


def perturbate_node(M, adjacency_matrix, top_k, status):
    degree = torch.sum(adjacency_matrix, dim=1)
    degree = degree.view(1, 1, -1, 1)
    degree = to_device(degree)
    perturbed_M = M * degree
    flattened_M = perturbed_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    _, indices = torch.topk(flattened_M, top_k, dim=2, largest=status, sorted=False)
    mask = torch.zeros_like(flattened_M, dtype=torch.bool)
    mask.scatter_(2, indices, True)
    top_k_M = flattened_M * mask
    top_k_M = top_k_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0), top_k_M)
    return top_k_M


def degreeCentrality(M, adjacency_matrix, top_k, status):
    adj_numpy = adjacency_matrix.cpu().numpy()
    G = nx.from_numpy_array(adj_numpy)
    degrees = dict(G.degree())
    degree_values = torch.tensor(list(degrees.values()), dtype=M.dtype, device=M.device)
    degree_values = degree_values.view(1, 1, -1, 1)
    # degree_values = to_device(degree_values)
    perturbed_M = M * degree_values
    flattened_M = perturbed_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    _, indices = torch.topk(flattened_M, top_k, dim=2, largest=status, sorted=False)
    mask = torch.zeros_like(flattened_M, dtype=torch.bool)
    mask.scatter_(2, indices, True)
    top_k_M = flattened_M * mask
    top_k_M = top_k_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0, device=M.device), top_k_M)
    return top_k_M


def perturbate_node_random(M, top_k):
    flattened_M = M.view(M.size(0), M.size(1), -1, M.size(-1))
    num_elements = flattened_M.size(2)
    random_indices = torch.randperm(num_elements, device=flattened_M.device)[:top_k]
    random_indices = random_indices.view(1, 1, top_k, 1).expand(flattened_M.size(0), flattened_M.size(1), top_k, flattened_M.size(-1))
    mask = torch.zeros_like(flattened_M, dtype=torch.bool, device=flattened_M.device)
    mask.scatter_(2, random_indices, True)
    top_k_M = flattened_M * mask
    top_k_M = top_k_M.view(M.size(0), M.size(1), -1, M.size(-1))
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0, device=top_k_M.device), top_k_M)
    return top_k_M


def closenessCentrality(M, adjacency_matrix, top_k, status):
    adj_numpy = adjacency_matrix.cpu().numpy()
    G = nx.from_numpy_array(adj_numpy)
    closeness_centrality_dict = nx.closeness_centrality(G)
    closeness_centrality = torch.tensor(list(closeness_centrality_dict.values()), dtype=M.dtype, device=M.device)
    closeness_centrality = closeness_centrality.view(1, 1, -1, 1)
    perturbed_M = M * closeness_centrality
    flattened_M = perturbed_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    _, indices = torch.topk(flattened_M, top_k, dim=2, largest=status, sorted=False)
    mask = torch.zeros_like(flattened_M, dtype=torch.bool)
    mask.scatter_(2, indices, True)
    top_k_M = flattened_M * mask
    top_k_M = top_k_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0), top_k_M)
    return top_k_M


def betweennessCentrality(M, adjacency_matrix, top_k, status):
    adj_numpy = adjacency_matrix.cpu().numpy()
    G = nx.from_numpy_array(adj_numpy)
    betweenness_centrality_dict = nx.betweenness_centrality(G)
    betweenness_centrality = torch.tensor(list(betweenness_centrality_dict.values()), dtype=M.dtype, device=M.device)
    betweenness_centrality = betweenness_centrality.view(1, 1, -1, 1)
    perturbed_M = M * betweenness_centrality
    flattened_M = perturbed_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    _, indices = torch.topk(flattened_M, top_k, dim=2, largest=status, sorted=False)
    mask = torch.zeros_like(flattened_M, dtype=torch.bool)
    mask.scatter_(2, indices, True)
    top_k_M = flattened_M * mask
    top_k_M = top_k_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0), top_k_M)
    return top_k_M


def eigenvalueCentrality(M, adjacency_matrix, top_k, status):
    adj_numpy = adjacency_matrix.cpu().numpy()
    G = nx.from_numpy_array(adj_numpy)
    eigenvector_centrality_dict = nx.eigenvector_centrality_numpy(G)
    eigenvector_centrality = torch.tensor(list(eigenvector_centrality_dict.values()), dtype=M.dtype, device=M.device)
    eigenvector_centrality = eigenvector_centrality.view(1, 1, -1, 1)
    perturbed_M = M * eigenvector_centrality
    flattened_M = perturbed_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    _, indices = torch.topk(flattened_M, top_k, dim=2, largest=status, sorted=False)
    mask = torch.zeros_like(flattened_M, dtype=torch.bool)
    mask.scatter_(2, indices, True)
    top_k_M = flattened_M * mask
    top_k_M = top_k_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0), top_k_M)
    return top_k_M

def pageRank(M, adjacency_matrix, top_k, status):
    adj_numpy = adjacency_matrix.cpu().numpy()
    G = nx.from_numpy_array(adj_numpy)
    pagerank_dict = nx.pagerank(G)
    pagerank = torch.tensor(list(pagerank_dict.values()), dtype=M.dtype, device=M.device)
    pagerank = pagerank.view(1, 1, -1, 1)
    perturbed_M = M * pagerank
    flattened_M = perturbed_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    _, indices = torch.topk(flattened_M, top_k, dim=2, largest=status, sorted=False)
    mask = torch.zeros_like(flattened_M, dtype=torch.bool)
    mask.scatter_(2, indices, True)
    top_k_M = flattened_M * mask
    top_k_M = top_k_M.view(perturbed_M.size(0), perturbed_M.size(1), -1, perturbed_M.size(-1))
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0), top_k_M)
    return top_k_M


class FadeMovingAverage_TopK(Pertubation):
    def __init__(self, device, eps=1.0e-7, alpha_init=0.9):
        super().__init__(device, eps)
        self.alpha = torch.tensor(alpha_init, requires_grad=True, device=device)
    
    def adjust_mask_tensor(self, mask_tensor, num_nodes):
        '''
        Adjusts mask_tensor to have the correct number of nodes.
        '''
        current_nodes = mask_tensor.size(2)
        if current_nodes < num_nodes:
            pad_size = num_nodes - current_nodes
            mask_tensor = torch.cat([mask_tensor, torch.zeros(mask_tensor.size(0), mask_tensor.size(1), pad_size, mask_tensor.size(3), device=mask_tensor.device)], dim=2)
        elif current_nodes > num_nodes:
            mask_tensor = mask_tensor[:, :, :num_nodes, :]
        return mask_tensor


    def apply(self, X, mask_tensor, top_k, status):
        '''
        X: [batch_size, channels, num_nodes, time_steps]
        mask_tensor: [batch_size, channels, num_nodes, time_steps]
        top_k: number of top time steps to select based on influence
        '''
        super().apply(X, mask_tensor)
        # Ensure mask_tensor has the correct shape along the num_nodes dimension
        mask_tensor = self.adjust_mask_tensor(mask_tensor, X.size(2))
        # Calculate the moving average across time steps
        moving_average = torch.mean(X, dim=-1, keepdim=True)  # [batch_size, channels, num_nodes, 1]
        moving_average_tilted = moving_average.expand_as(X)  # [batch_size, channels, num_nodes, time_steps]
        # Expand mask_tensor to match X's shape
        mask_tensor_expanded = mask_tensor.expand_as(X)
        # Apply perturbation
        X_pert = mask_tensor_expanded * X + (1 - mask_tensor_expanded) * moving_average_tilted
        # Calculate the influence scores for each time step
        influence_scores = torch.abs(X - moving_average_tilted)  # [batch_size, channels, num_nodes, time_steps]
        influence_scores = torch.mean(influence_scores, dim=(0, 1, 2))  # Average across batch_size, channels, and nodes
        _, top_indices = torch.topk(influence_scores, k=top_k, largest=status)
        top_k_mask = torch.zeros_like(X, dtype=torch.bool)
        top_k_mask[:, :, :, top_indices] = True
        X_pert_top_k = torch.where(top_k_mask, X_pert, torch.zeros_like(X))
        return X_pert_top_k, top_indices

    
class FadeMovingAverage_Random(Pertubation):
    def __init__(self, device, eps=1.0e-7, alpha_init=0.9):
        super().__init__(device, eps)
        self.alpha = torch.tensor(alpha_init, requires_grad=True, device=device)
    
    def apply(self, X, mask_tensor, top_k):
        '''
        X: [batch_size, channels, num_nodes, time_steps]
        mask_tensor: [batch_size, channels, num_nodes, time_steps]
        top_k: number of time steps to select randomly
        '''
        super().apply(X, mask_tensor)
        # Ensure mask_tensor has the correct shape along the num_nodes dimension
        mask_tensor = self.adjust_mask_tensor(mask_tensor, X.size(2))
        # Calculate the moving average across time steps
        moving_average = torch.mean(X, dim=-1, keepdim=True)  # [batch_size, channels, num_nodes, 1]
        moving_average_tilted = moving_average.expand_as(X)  # [batch_size, channels, num_nodes, time_steps]
        # Expand mask_tensor to match X's shape
        mask_tensor_expanded = mask_tensor.expand_as(X)
        # Apply perturbation
        X_pert = mask_tensor_expanded * X + (1 - mask_tensor_expanded) * moving_average_tilted
        random_indices = torch.randint(0, X.size(-1), (top_k,), device=self.device)
        random_indices_sorted = torch.sort(random_indices).indices
        random_mask = torch.zeros(X.size(-1), device=self.device, dtype=torch.bool)
        random_mask[random_indices_sorted] = True
        random_mask_expanded = random_mask.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand_as(X)
        X_pert_random = torch.where(random_mask_expanded, X_pert, torch.zeros_like(X))
        return X_pert_random, random_indices_sorted
    
    
    


# class MSTEWrapper(nn.Module):
#     def __init__(self, model: nn.Module, adj_mx: torch.Tensor):
#         super(MSTEWrapper, self).__init__()
#         self.model = model
#         self.adj_mx = adj_mx

#     def forward(self, backcast: torch.Tensor):
#         return self.model(backcast, self.adj_mx)

class MSTEWrapper(nn.Module):
    def __init__(self, model: nn.Module, future_data: torch.Tensor, batch_seen: int, epoch: int, train: bool):
        super(MSTEWrapper, self).__init__()
        self.model = model
        self.future_data = future_data
        self.batch_seen = batch_seen
        self.epoch = epoch
        self.train = train

    def forward(self, history_data: torch.Tensor):
        return self.model(
            history_data=history_data,
            future_data=self.future_data,
            batch_seen=self.batch_seen,
            epoch=self.epoch,
            train=self.train
        )

def calculate_Lime(model, X, future_data, batch_seen, epoch, top_k, status, train=True):
    model_wrapper = MSTEWrapper(model, future_data=future_data, batch_seen=batch_seen, epoch=epoch, train=train).cuda()
    lime = Lime(model_wrapper)
    target = (0, 0)
    top_k_M_all = torch.zeros_like(X)
    
    with torch.no_grad():  
        for i in range(X.shape[0]):
            explanation = lime.attribute(X[i:i+1], target=target)
            top_k_values, top_k_indices = torch.topk(explanation, top_k, dim=2, largest=status, sorted=False)
            mask = torch.zeros_like(explanation, dtype=torch.bool)
            mask.scatter_(2, top_k_indices, True)
            top_k_M = explanation * mask
            epsilon = 1e-6
            top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0).cuda(), top_k_M)
            top_k_M_all[i:i+1] = top_k_M
    return top_k_M_all


def calculate_DeepLift(model, X, future_data, batch_seen, epoch, top_k, status, train=True):
    model_wrapper = MSTEWrapper(model, future_data=future_data, batch_seen=batch_seen, epoch=epoch, train=train).cuda()
    target = target = (0, 0)
    deeplift = DeepLift(model_wrapper)
    attributions, _ = deeplift.attribute(X, target=target, return_convergence_delta=True)
    top_k_values, top_k_indices = torch.topk(attributions, top_k, dim=2, largest=status, sorted=False)
    mask = torch.zeros_like(attributions, dtype=torch.bool)
    mask.scatter_(2, top_k_indices, True)
    top_k_M = attributions * mask
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0), top_k_M)
    return top_k_M
    
    

def calculate_GradientShap(model, X, future_data, batch_seen, epoch, top_k, status, train=True):
    model_wrapper = MSTEWrapper(model, future_data=future_data, batch_seen=batch_seen, epoch=epoch, train=train).cuda()
    target = target = (0, 0)
    gradientShap = GradientShap(model_wrapper)
    baselines = torch.zeros_like(X)
    attributions, _ = gradientShap.attribute(X, baselines, target=target, return_convergence_delta=True)
    top_k_values, top_k_indices = torch.topk(attributions, top_k, dim=2, largest=status, sorted=False)
    mask = torch.zeros_like(attributions, dtype=torch.bool)
    mask.scatter_(2, top_k_indices, True)
    top_k_M = attributions * mask
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0), top_k_M)
    return top_k_M

def calculate_DeepLiftShap(model, X, future_data, batch_seen, epoch, top_k, status, train=True):
    model_wrapper = MSTEWrapper(model, future_data=future_data, batch_seen=batch_seen, epoch=epoch, train=train).cuda()
    deeplift_shap = DeepLiftShap(model_wrapper)
    target = target = (0, 0)
    baseline = torch.zeros_like(X).cuda()
    baselines = baseline.repeat(X.size(0), 1, 1, 1)
    # Calculate the attributions
    attributions = deeplift_shap.attribute(X, baselines=baselines, target=target)
    # Assume the `target` is the class index you are interested in, or None for all outputs
    # Select the top-k attributions
    top_k_values, top_k_indices = torch.topk(attributions, top_k, dim=2, largest=status, sorted=False)
    mask = torch.zeros_like(attributions, dtype=torch.bool)
    mask.scatter_(2, top_k_indices, True)
    top_k_M = attributions * mask
    epsilon = 1e-6
    top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0).cuda(), top_k_M)
    return top_k_M

# def calculate_Lime(model, X, future_data, batch_seen, epoch, top_k, status, train=True):
#     model_wrapper = MSTEWrapper(model, future_data=future_data, batch_seen=batch_seen, epoch=epoch, train=train).cuda()
#     lime = Lime(model_wrapper)
#     target = (0, 0)
#     top_k_M_all = torch.zeros_like(X)
#     for i in range(X.shape[0]):
#         explanation = lime.attribute(X[i:i+1], target=target)
#         top_k_values, top_k_indices = torch.topk(explanation, top_k, dim=2, largest=status, sorted=False)
#         mask = torch.zeros_like(explanation, dtype=torch.bool)
#         mask.scatter_(2, top_k_indices, True)
#         top_k_M = explanation * mask
#         epsilon = 1e-6
#         top_k_M = torch.where(torch.abs(top_k_M) < epsilon, torch.tensor(0.0).cuda(), top_k_M)
#         top_k_M_all[i:i+1] = top_k_M
#     return top_k_M_all




#========================================================================================
class MSTEWrapperShap(nn.Module):
    def __init__(self, model: nn.Module, future_data: torch.Tensor, batch_seen: int, epoch: int, train: bool):
        super(MSTEWrapperShap, self).__init__()
        self.model = model
        self.future_data = future_data
        self.batch_seen = batch_seen
        self.epoch = epoch
        self.train_mode = train

    def forward(self, x: torch.Tensor):
        # x: [batch, time, node, feature] → permute to [batch, feature, node, time] if needed by model
        out=  self.model(
            history_data=x,
            future_data=self.future_data,
            batch_seen=self.batch_seen,
            epoch=self.epoch,
            train=self.train_mode
        )
        # print("Model output shape:", out.shape)
        out = out.mean(dim=1).squeeze(-1)
        return out
def calculate_Shap(model, X, future_data, batch_seen, epoch, top_k=10, status=True, train=True, target_index=None):
    background_data = X[:10].cuda()

    model_wrapper = MSTEWrapperShap(model, future_data=future_data, batch_seen=batch_seen, epoch=epoch, train=train).cuda()
    model_wrapper.eval()

    explainer = shap.DeepExplainer(model_wrapper, background_data)

    if target_index is not None:
        shap_values = explainer.shap_values(X.cuda(), ranked_outputs=None, output_indexes=target_index)
    else:
        shap_values = explainer.shap_values(X.cuda())

    shap_tensor = torch.from_numpy(shap_values[0]).abs()  # đảm bảo không cần requires_grad

    importance = shap_tensor.sum(dim=(1, 3))  # [B, 207]
    top_k_values, top_k_indices = torch.topk(importance, top_k, dim=1, largest=status, sorted=False)
    
    mask = torch.zeros_like(importance, dtype=torch.bool)
    mask.scatter_(1, top_k_indices, True)

    return top_k_values




class FadeMovingAverage_GRU(Pertubation):
    def __init__(self, device, eps=1.0e-7, alpha_init=0.9):
        super().__init__(device, eps)
        self.alpha = torch.tensor(alpha_init, requires_grad=True, device=device)
        self.gru = nn.GRU(input_size=2, hidden_size=2, batch_first=True).to(device)
        
    def adjust_mask_tensor(self, mask_tensor, num_nodes):
        '''
        Adjusts mask_tensor to have the correct number of nodes.
        '''
        current_nodes = mask_tensor.size(2)
        if current_nodes < num_nodes:
            pad_size = num_nodes - current_nodes
            mask_tensor = torch.cat([mask_tensor, torch.zeros(mask_tensor.size(0), mask_tensor.size(1), pad_size, mask_tensor.size(3), device=mask_tensor.device)], dim=2)
        elif current_nodes > num_nodes:
            mask_tensor = mask_tensor[:, :, :num_nodes, :]
        return mask_tensor

    
    def apply(self, X, mask_tensor, top_k, status):
        '''
        X: [batch_size, channels, num_nodes, time_steps]
        mask_tensor: [batch_size, channels, num_nodes, time_steps]
        top_k: number of top time steps to select based on influence
        '''
        super().apply(X, mask_tensor)
        mask_tensor = self.adjust_mask_tensor(mask_tensor, X.size(2))
        # Reshape X for GRU input: [batch_size * num_nodes, time_steps, channels]
        batch_size, channels, num_nodes, time_steps = X.size()
        X_reshaped = X.permute(0, 2, 3, 1).reshape(batch_size * num_nodes, time_steps, channels)  # [batch_size * num_nodes, time_steps, channels]
        # Pass through GRU
        gru_out, _ = self.gru(X_reshaped)  # [batch_size * num_nodes, time_steps, hidden_size]
        gru_out = gru_out[:, -1, :]  # Take the output of the last time step [batch_size * num_nodes, hidden_size]
        gru_out = gru_out.reshape(batch_size, num_nodes, -1)  # [batch_size, num_nodes, hidden_size]
        gru_out = gru_out.permute(0, 2, 1)  # [batch_size, hidden_size, num_nodes]
        # Expand the GRU output to match the original time steps
        gru_out_expanded = gru_out.unsqueeze(3).expand(-1, -1, -1, time_steps)  # [batch_size, hidden_size, num_nodes, time_steps]
        # Expand mask_tensor to match X's shape
        mask_tensor_expanded = mask_tensor.expand_as(X)
        # Apply perturbation
        X_pert = mask_tensor_expanded * X + (1 - mask_tensor_expanded) * gru_out_expanded
        # Calculate the influence scores for each time step
        influence_scores = torch.abs(X - gru_out_expanded)  # [batch_size, channels, num_nodes, time_steps]
        influence_scores = torch.mean(influence_scores, dim=(0, 1, 2)) 
        _, top_indices = torch.topk(influence_scores, k=top_k, largest=status)
        top_k_mask = torch.zeros_like(X, dtype=torch.bool)
        top_k_mask[:, :, :, top_indices] = True
        X_pert_top_k = torch.where(top_k_mask, X_pert, torch.zeros_like(X))
        return X_pert_top_k, top_indices

    

class FadeMovingAverage_TopK_DynaMask(Pertubation):
    def __init__(self, device, eps=1.0e-7, alpha_init=0.9):
        super().__init__(device, eps)
        self.alpha = torch.tensor(alpha_init, requires_grad=True, device=device)

    def apply(self, X, mask_tensor, top_k, status=True):
        """
        Dynamask-style perturbation theo thời gian:
        - Per-sample saliency trên thời gian
        - Giữ lại top-k timestep quan trọng nhất cho mỗi sample riêng biệt

        Args:
            X: Tensor [B, C, N, T]
            mask_tensor: Tensor [B, C, N, T] (thường là saliency map)
            top_k: số lượng timestep quan trọng giữ lại
            status: True → giữ top-k lớn nhất (quan trọng nhất), False → giữ nhỏ nhất

        Returns:
            X_pert_top_k: [B, C, N, T] sau khi apply mask động
            top_indices: List[int] các timestep được giữ lại per sample (chỉ dùng để debug)
        """
        super().apply(X, mask_tensor)
        B, C, N, T = X.shape

        # Tính saliency trung bình theo node và channel để có importance theo timestep
        saliency_time = mask_tensor.mean(dim=(1, 2))  # [B, T]

        # Khởi tạo mask thời gian [B, T] với 0
        time_mask = torch.full_like(saliency_time, 0.0)  # [B, T]

        # Lấy top-k timestep theo từng sample
        top_indices_list = []
        for i in range(B):
            top_indices = torch.topk(saliency_time[i], k=top_k, largest=status).indices  # [top_k]
            top_indices_list.append(top_indices)
            time_mask[i, top_indices] = 1.0

        # Chuyển time_mask về [B, 1, 1, T] để broadcast với X
        time_mask = time_mask.view(B, 1, 1, T)  # [B, 1, 1, T]

        # Tính moving average theo thời gian
        moving_avg = X.mean(dim=-1, keepdim=True)  # [B, C, N, 1]
        moving_avg = moving_avg.expand_as(X)      # [B, C, N, T]

        # Apply mask: timestep quan trọng giữ lại X, còn lại dùng moving average
        X_pert = time_mask * X + (1 - time_mask) * moving_avg

        return X_pert, top_indices_list
    
    

class LearnedPerturbationTime(Pertubation):
    def __init__(self, device, mask_temperature=1.0, perturb_style='mean', eps=1e-7):
        """
        Args:
            device: Thiết bị CUDA/CPU
            mask_temperature: hệ số nhiệt cho softmax của mask
            perturb_style: 'mean' | 'zero' | 'learn' (learn = cần gắn thêm vào optimizer)
        """
        super().__init__(device, eps)
        self.mask_temperature = mask_temperature
        self.perturb_style = perturb_style
        self.learned_perturb = None  # chỉ dùng nếu perturb_style == 'learn'

    def apply(self, X, mask_tensor=None, top_k=None, status=True):
        """
        Args:
            X: Tensor input [B, C, N, T]
            mask_tensor: Tensor saliency [B, C, N, T] (nếu None, sẽ dùng chính X)
            top_k: nếu set, sẽ hard-mask giữ lại top-k timestep
            status: nếu top_k!=None → chọn top-k lớn nhất hoặc nhỏ nhất
        Returns:
            X_pert: [B, C, N, T] - tensor đã được perturb
            mask_soft: [B, 1, 1, T] - mask thời gian đã học
        """
        B, C, N, T = X.shape

        if mask_tensor is None:
            mask_tensor = X.detach()

        # Tính saliency theo thời gian: trung bình theo node + channel
        saliency = mask_tensor.mean(dim=(1, 2))  # [B, T]

        # Tạo mask mềm (soft attention)
        mask_weights = F.softmax(saliency / self.mask_temperature, dim=1)  # [B, T]

        if top_k is not None:
            # Hard mask nếu yêu cầu top-k
            hard_mask = torch.zeros_like(mask_weights)
            topk_idx = torch.topk(mask_weights, top_k, dim=1, largest=status).indices
            for i in range(B):
                hard_mask[i, topk_idx[i]] = 1.0
            mask_weights = hard_mask  # override

        # Đưa về shape [B, 1, 1, T] để broadcast
        mask_soft = mask_weights.view(B, 1, 1, T)

        # Tạo perturbation
        if self.perturb_style == 'zero':
            perturb = torch.zeros_like(X)
        elif self.perturb_style == 'mean':
            perturb = X.mean(dim=-1, keepdim=True).expand_as(X)  # [B, C, N, T]
        elif self.perturb_style == 'learn':
            if self.learned_perturb is None:
                self.learned_perturb = nn.Parameter(torch.randn(B, C, N, T, device=X.device))
            perturb = self.learned_perturb
        else:
            raise ValueError(f"Unknown perturb_style: {self.perturb_style}")

        # Áp dụng công thức: M·X + (1-M)·P
        X_pert = mask_soft * X + (1 - mask_soft) * perturb

        return X_pert, mask_soft


class GNNExplainerTS(nn.Module):
    """
    GNN-Explainer adapted for Time Series Forecasting.
    Based on: https://arxiv.org/abs/1903.03894
    
    This module learns masks for both spatial (nodes) and temporal (timesteps) dimensions
    to explain which sensors and time steps are most important for predictions.
    
    Architecture from the paper:
        X (input) + M (mask) -> Π_S(·) + Π_T(·) -> f(·) -> predictions
        Optimize M to minimize L_explain
    
    Args:
        num_nodes: Number of spatial nodes/sensors
        num_timesteps: Number of temporal steps
        adjacency_matrix: Graph adjacency matrix for spatial regularization
        device: torch device
        mask_activation: Activation for masks ('sigmoid' or 'relu')
        coeffs: Dictionary of loss coefficients
    """
    
    def __init__(
        self,
        num_nodes,
        num_timesteps,
        adjacency_matrix=None,
        device='cuda',
        mask_activation='sigmoid',
        learning_rate=0.01,
        coeffs=None
    ):
        super(GNNExplainerTS, self).__init__()
        
        self.num_nodes = num_nodes
        self.num_timesteps = num_timesteps
        self.device = device
        self.mask_activation = mask_activation
        
        # Initialize learnable masks
        # Spatial mask: [num_nodes] - one value per node
        self.spatial_mask = nn.Parameter(torch.FloatTensor(num_nodes))
        nn.init.normal_(self.spatial_mask, mean=1.0, std=0.1)
        
        # Temporal mask: [num_timesteps] - one value per timestep
        self.temporal_mask = nn.Parameter(torch.FloatTensor(num_timesteps))
        nn.init.normal_(self.temporal_mask, mean=1.0, std=0.1)
        
        # Adjacency matrix for spatial regularization
        if adjacency_matrix is not None:
            self.register_buffer('adj_matrix', adjacency_matrix)
            # Compute Laplacian for smoothness regularization
            degree = torch.sum(adjacency_matrix, dim=1)
            D = torch.diag(degree)
            self.register_buffer('laplacian', D - adjacency_matrix)
        else:
            self.adj_matrix = None
            self.laplacian = None
        
        # Loss coefficients (default from GNN-Explainer paper)
        if coeffs is None:
            self.coeffs = {
                'pred': 1.0,           # Prediction fidelity
                'spatial_size': 0.005,  # Spatial mask sparsity
                'temporal_size': 0.005, # Temporal mask sparsity
                'spatial_ent': 0.1,     # Spatial mask entropy
                'temporal_ent': 0.1,    # Temporal mask entropy
                'lap': 0.1,             # Laplacian smoothness
            }
        else:
            self.coeffs = coeffs
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            [self.spatial_mask, self.temporal_mask],
            lr=learning_rate
        )
        
    def get_masked_input(self, X):
        """
        Apply learned masks to input tensor.
        
        Args:
            X: Input tensor [batch_size, channels, num_nodes, num_timesteps]
            
        Returns:
            X_masked: Masked input tensor with same shape
            spatial_mask_applied: Applied spatial mask [num_nodes]
            temporal_mask_applied: Applied temporal mask [num_timesteps]
        """
        # Apply activation to masks
        if self.mask_activation == 'sigmoid':
            spatial_mask = torch.sigmoid(self.spatial_mask)
            temporal_mask = torch.sigmoid(self.temporal_mask)
        elif self.mask_activation == 'relu':
            spatial_mask = F.relu(self.spatial_mask)
            temporal_mask = F.relu(self.temporal_mask)
        else:
            spatial_mask = self.spatial_mask
            temporal_mask = self.temporal_mask
        
        # Reshape masks for broadcasting
        # Spatial: [1, 1, num_nodes, 1]
        # Temporal: [1, 1, 1, num_timesteps]
        spatial_mask_bc = spatial_mask.view(1, 1, -1, 1)
        temporal_mask_bc = temporal_mask.view(1, 1, 1, -1)
        
        # Combined mask (element-wise product)
        combined_mask = spatial_mask_bc * temporal_mask_bc
        
        # Apply mask to input
        # For GNN-Explainer, we typically replace masked values with mean or noise
        # Use stop_gradient approach: only optimize masks, not the mean replacement value
        mean_value = torch.mean(X, dim=(2, 3), keepdim=True)
        # Use detach only on the replacement part to prevent gradients flowing through mean
        X_masked = combined_mask * X + (1 - combined_mask) * mean_value.detach()
        
        return X_masked, spatial_mask, temporal_mask
    
    def forward(self, X, model, target_output=None):
        """
        Forward pass with masked input through the blackbox model.
        
        Args:
            X: Input tensor [batch_size, channels, num_nodes, num_timesteps]
            model: Blackbox model to explain
            target_output: Target prediction to match (if None, use original model output)
            
        Returns:
            prediction: Model prediction with masked input
            spatial_mask: Applied spatial mask
            temporal_mask: Applied temporal mask
        """
        X_masked, spatial_mask, temporal_mask = self.get_masked_input(X)
        
        # X_masked should inherit requires_grad from X and masks
        # No need to manually set it if X already has it
        
        # Forward through blackbox model (gradients enabled)
        prediction = model(X_masked)
        
        # Handle dict output
        if isinstance(prediction, dict):
            prediction = prediction.get('prediction', prediction)
        
        return prediction, spatial_mask, temporal_mask
    
    def compute_loss(self, masked_pred, target_pred, spatial_mask, temporal_mask):
        """
        Compute explanation loss following GNN-Explainer methodology.
        
        Loss = pred_loss + size_loss + entropy_loss + laplacian_loss
        
        Args:
            masked_pred: Prediction from masked input
            target_pred: Target prediction to match (from original model)
            spatial_mask: Current spatial mask
            temporal_mask: Current temporal mask
            
        Returns:
            loss: Total loss
            loss_dict: Dictionary of individual loss components
        """
        # 1. Prediction fidelity loss - want masked model to match original
        pred_loss = F.mse_loss(masked_pred, target_pred)
        
        # 2. Size regularization - encourage sparse masks
        spatial_size_loss = self.coeffs['spatial_size'] * torch.sum(spatial_mask)
        temporal_size_loss = self.coeffs['temporal_size'] * torch.sum(temporal_mask)
        
        # 3. Entropy regularization - encourage binary masks (0 or 1)
        eps = 1e-7  # For numerical stability
        spatial_ent = -spatial_mask * torch.log(spatial_mask + eps) - \
                      (1 - spatial_mask) * torch.log(1 - spatial_mask + eps)
        spatial_ent_loss = self.coeffs['spatial_ent'] * torch.mean(spatial_ent)
        
        temporal_ent = -temporal_mask * torch.log(temporal_mask + eps) - \
                       (1 - temporal_mask) * torch.log(1 - temporal_mask + eps)
        temporal_ent_loss = self.coeffs['temporal_ent'] * torch.mean(temporal_ent)
        
        # 4. Laplacian smoothness - encourage spatially smooth masks
        if self.laplacian is not None:
            lap_loss = self.coeffs['lap'] * torch.matmul(
                torch.matmul(spatial_mask.unsqueeze(0), self.laplacian),
                spatial_mask.unsqueeze(1)
            ).squeeze()
        else:
            lap_loss = torch.tensor(0.0, device=self.device)
        
        # Total loss
        total_loss = (pred_loss + 
                     spatial_size_loss + temporal_size_loss +
                     spatial_ent_loss + temporal_ent_loss +
                     lap_loss)
        
        loss_dict = {
            'total': total_loss.item(),
            'pred': pred_loss.item(),
            'spatial_size': spatial_size_loss.item(),
            'temporal_size': temporal_size_loss.item(),
            'spatial_ent': spatial_ent_loss.item(),
            'temporal_ent': temporal_ent_loss.item(),
            'lap': lap_loss.item() if isinstance(lap_loss, torch.Tensor) else lap_loss
        }
        
        return total_loss, loss_dict
    
    def explain(
        self,
        X,
        model,
        num_epochs=100,
        verbose=False,
        target_output=None
    ):
        """
        Main method to explain predictions by optimizing masks.
        
        Args:
            X: Input tensor [batch_size, channels, num_nodes, num_timesteps]
            model: Blackbox model to explain (can be nn.Module or callable function)
            num_epochs: Number of optimization epochs
            verbose: Print training progress
            target_output: Target prediction (if None, use original model output)
            
        Returns:
            spatial_mask: Learned spatial importance [num_nodes]
            temporal_mask: Learned temporal importance [num_timesteps]
            loss_history: List of loss dictionaries per epoch
        """
        # CRITICAL: Enable gradients explicitly since validation context has torch.no_grad()
        with torch.enable_grad():
            # Don't set model to eval mode here! We need gradients to flow through it
            # The model parameters should already be frozen (requires_grad=False)
            # but we need train mode for gradient computation
            
            # Ensure X has gradients enabled by cloning if necessary
            if not X.requires_grad:
                X = X.clone().requires_grad_(True)
            else:
                X = X.clone()
            
            # Get target prediction from original input if not provided
            if target_output is None:
                with torch.no_grad():
                    target_output = model(X)
                    if isinstance(target_output, dict):
                        target_output = target_output.get('prediction', target_output)
            
            # Ensure target_output is detached (no gradients needed for target)
            if isinstance(target_output, torch.Tensor):
                target_output = target_output.detach()
            else:
                target_output = target_output
            
            loss_history = []
            
            for epoch in range(num_epochs):
                self.optimizer.zero_grad()
                
                # Forward pass with masked input
                masked_pred, spatial_mask, temporal_mask = self.forward(X, model, target_output)
                
                # Compute loss
                loss, loss_dict = self.compute_loss(
                    masked_pred, target_output,
                    spatial_mask, temporal_mask
                )
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                loss_history.append(loss_dict)
                
                if verbose and epoch % 10 == 0:
                    print(f"Epoch {epoch}/{num_epochs}: "
                          f"Loss={loss_dict['total']:.4f}, "
                          f"Pred={loss_dict['pred']:.4f}, "
                          f"Spatial_size={loss_dict['spatial_size']:.4f}, "
                          f"Temporal_size={loss_dict['temporal_size']:.4f}")
            
            # Return final masks (still within enable_grad context)
            if self.mask_activation == 'sigmoid':
                final_spatial_mask = torch.sigmoid(self.spatial_mask)
                final_temporal_mask = torch.sigmoid(self.temporal_mask)
            elif self.mask_activation == 'relu':
                final_spatial_mask = F.relu(self.spatial_mask)
                final_temporal_mask = F.relu(self.temporal_mask)
            else:
                final_spatial_mask = self.spatial_mask
                final_temporal_mask = self.temporal_mask
            
            return final_spatial_mask, final_temporal_mask, loss_history
    
    def get_top_k_features(self, k_spatial=10, k_temporal=10, select_important=True):
        """
        Get top-k most important or least important spatial and temporal features.
        
        Args:
            k_spatial: Number of top spatial features to return
            k_temporal: Number of top temporal features to return
            select_important: If True, select most important (largest scores) - for fidelity-
                            If False, select least important (smallest scores) - for fidelity+
            
        Returns:
            top_spatial_indices: Indices of top-k spatial features
            top_temporal_indices: Indices of top-k temporal features
            spatial_scores: Importance scores for spatial features
            temporal_scores: Importance scores for temporal features
        """
        with torch.no_grad():
            if self.mask_activation == 'sigmoid':
                spatial_scores = torch.sigmoid(self.spatial_mask)
                temporal_scores = torch.sigmoid(self.temporal_mask)
            elif self.mask_activation == 'relu':
                spatial_scores = F.relu(self.spatial_mask)
                temporal_scores = F.relu(self.temporal_mask)
            else:
                spatial_scores = self.spatial_mask
                temporal_scores = self.temporal_mask
            
            # Get top-k indices (largest=True for important, largest=False for unimportant)
            top_spatial_values, top_spatial_indices = torch.topk(
                spatial_scores, min(k_spatial, self.num_nodes), largest=select_important
            )
            top_temporal_values, top_temporal_indices = torch.topk(
                temporal_scores, min(k_temporal, self.num_timesteps), largest=select_important
            )
        
        return (top_spatial_indices.cpu().numpy(),
                top_temporal_indices.cpu().numpy(),
                spatial_scores.cpu().numpy(),
                temporal_scores.cpu().numpy())


def calculate_GNNExplainer(
    X,
    model,
    adjacency_matrix=None,
    num_epochs=100,
    device='cuda',
    verbose=False,
    learning_rate=0.01,
    coeffs=None,
    select_important=True,
    k_spatial=10,
    k_temporal=10
):
    """
    Helper function to run GNN-Explainer on time series data.
    
    Args:
        X: Input tensor [batch_size, channels, num_nodes, num_timesteps]
        model: Blackbox model to explain (can be nn.Module or callable function)
        adjacency_matrix: Graph adjacency matrix [num_nodes, num_nodes]
        num_epochs: Number of optimization epochs
        device: torch device
        verbose: Print training progress
        learning_rate: Learning rate for mask optimization
        coeffs: Loss coefficient dictionary
        select_important: If True, select most important features (fidelity-)
                         If False, select least important features (fidelity+)
        k_spatial: Number of top spatial features to return
        k_temporal: Number of top temporal features to return
        
    Returns:
        spatial_mask: Learned spatial importance [num_nodes]
        temporal_mask: Learned temporal importance [num_timesteps]
        loss_history: Training loss history
        explainer: The GNNExplainerTS instance
        top_spatial_indices: Indices of selected spatial features
        top_temporal_indices: Indices of selected temporal features
    """
    batch_size, channels, num_nodes, num_timesteps = X.shape
    
    # Initialize explainer
    explainer = GNNExplainerTS(
        num_nodes=num_nodes,
        num_timesteps=num_timesteps,
        adjacency_matrix=adjacency_matrix,
        device=device,
        mask_activation='sigmoid',
        learning_rate=learning_rate,
        coeffs=coeffs
    ).to(device)
    
    # Run explanation
    spatial_mask, temporal_mask, loss_history = explainer.explain(
        X, model, num_epochs=num_epochs, verbose=verbose
    )
    
    # Get top-k features based on select_important flag
    top_spatial_indices, top_temporal_indices, spatial_scores, temporal_scores = \
        explainer.get_top_k_features(
            k_spatial=k_spatial, 
            k_temporal=k_temporal, 
            select_important=select_important
        )
    
    return spatial_mask, temporal_mask, loss_history, explainer, top_spatial_indices, top_temporal_indices
