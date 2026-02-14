from typing import Dict

import torch

from ..base_tsf_runner import BaseTimeSeriesForecastingRunner
from .pertubate import (FadeMovingAverage_TopK, FadeMovingAverage_GRU, LearnedPerturbationTime, 
                        FadeMovingAverage_TopK_DynaMask, calculate_Lime, calculate_DeepLift, 
                        calculate_GradientShap, calculate_Shap, calculate_DeepLiftShap, 
                        perturbate_node, degreeCentrality, closenessCentrality, 
                        betweennessCentrality, pageRank, perturbate_node_random, 
                        eigenvalueCentrality, GNNExplainerTS, calculate_GNNExplainer)
from basicts.utils import get_regular_settings, load_adj
from easytorch.device import to_device
adj, adj_mx = load_adj("datasets/" + "METR-LA" +
                     "/adj_mx.pkl", "doubletransition")
# adj_mx = torch.tensor(adj_mx).to(torch.device('cuda'))

adj_mx = torch.tensor(adj_mx)
adj_mx = to_device(adj_mx)


class SimpleTimeSeriesForecastingRunner(BaseTimeSeriesForecastingRunner):
    """
    A Simple Runner for Time Series Forecasting:
    Selects forward and target features. This runner is designed to handle most cases.

    Args:
        cfg (Dict): Configuration dictionary.
    """

    def __init__(self, cfg: Dict):

        super().__init__(cfg)
        self.forward_features = cfg['MODEL'].get('FORWARD_FEATURES', None)
        self.target_features = cfg['MODEL'].get('TARGET_FEATURES', None)
        self.target_time_series = cfg['MODEL'].get('TARGET_TIME_SERIES', None)
        self.forward_features_blackbox = cfg['BLACKBOX'].get('FORWARD_FEATURES', None)
        self.target_features_blackbox = cfg['BLACKBOX'].get('TARGET_FEATURES', None)
        self.target_time_series_blackbox = cfg['BLACKBOX'].get('TARGET_TIME_SERIES', None)
        
        # GNN-Explainer configuration for fidelity calculation
        # select_important=True: fidelity- (select most important nodes)
        # select_important=False: fidelity+ (select least important nodes)
        self.select_important = cfg.get('SELECT_IMPORTANT', True)
    def preprocessing(self, input_data: Dict) -> Dict:
        """Preprocess data.

        Args:
            input_data (Dict): Dictionary containing data to be processed.

        Returns:
            Dict: Processed data.
        """

        if self.scaler is not None:
            input_data['target'] = self.scaler.transform(input_data['target'])
            input_data['inputs'] = self.scaler.transform(input_data['inputs'])
        # TODO: add more preprocessing steps as needed.
        return input_data

    def postprocessing(self, input_data: Dict) -> Dict:
        """Postprocess data.

        Args:
            input_data (Dict): Dictionary containing data to be processed.

        Returns:
            Dict: Processed data.
        """

        # rescale data
        if self.scaler is not None and self.scaler.rescale:
            input_data['prediction'] = self.scaler.inverse_transform(
                input_data['prediction'])
            input_data['target'] = self.scaler.inverse_transform(
                input_data['target'])
            input_data['inputs'] = self.scaler.inverse_transform(
                input_data['inputs'])

        # subset forecasting
        if self.target_time_series is not None:
            input_data['target'] = input_data['target'][:,
                                                        :, self.target_time_series, :]
            input_data['prediction'] = input_data['prediction'][:,
                                                                :, self.target_time_series, :]

        # TODO: add more postprocessing steps as needed.
        return input_data

    # def forward(self, data: Dict, epoch: int = None, iter_num: int = None, train: bool = True, **kwargs) -> Dict:
    #     """
    #     Performs the forward pass for training, validation, and testing.

    #     Args:
    #         data (Dict): A dictionary containing 'target' (future data) and 'inputs' (history data) (normalized by self.scaler).
    #         epoch (int, optional): Current epoch number. Defaults to None.
    #         iter_num (int, optional): Current iteration number. Defaults to None.
    #         train (bool, optional): Indicates whether the forward pass is for training. Defaults to True.

    #     Returns:
    #         Dict: A dictionary containing the keys:
    #               - 'inputs': Selected input features.
    #               - 'prediction': Model predictions.
    #               - 'target': Selected target features.

    #     Raises:
    #         AssertionError: If the shape of the model output does not match [B, L, N].
    #     """

    #     data = self.preprocessing(data)

    #     # Preprocess input data
    #     future_data, history_data = data['target'], data['inputs']
    #     history_data = self.to_running_device(
    #         history_data)  # Shape: [B, L, N, C]
    #     future_data = self.to_running_device(
    #         future_data)    # Shape: [B, L, N, C]
    #     batch_size, length, num_nodes, _ = future_data.shape

    #     # Select input features
    #     history_data = self.select_input_features(history_data)
    #     future_data_4_dec = self.select_input_features(future_data)

    #     if not train:
    #         # For non-training phases, use only temporal features
    #         future_data_4_dec[..., 0] = torch.empty_like(
    #             future_data_4_dec[..., 0])

    #     # Forward pass through the model
    #     model_return = self.model(history_data=history_data, future_data=future_data_4_dec,
    #                               batch_seen=iter_num, epoch=epoch, train=train)
    #     blackbox_return = self.blackbox(history_data=history_data, future_data=future_data_4_dec,
    #                               batch_seen=iter_num, epoch=epoch, train=train)
    #     # Parse model return
    #     if isinstance(model_return, torch.Tensor):
    #         model_return = {'prediction': model_return}
    #     if 'inputs' not in model_return:
    #         model_return['inputs'] = self.select_target_features(history_data)
    #     if 'target' not in model_return:
    #         model_return['target'] = self.select_target_features(future_data)
    #     if isinstance(blackbox_return, torch.Tensor):
    #         blackbox_return = {'prediction': blackbox_return}
    #     if 'inputs' not in blackbox_return:
    #         blackbox_return['inputs'] = self.select_target_features(history_data)
    #     if 'target' not in blackbox_return:
    #         blackbox_return['target'] = self.select_target_features(future_data)

    #     # Ensure the output shape is correct
    #     assert list(model_return['prediction'].shape)[:3] == [batch_size, length, num_nodes], \
    #         "The shape of the output is incorrect. Ensure it matches [B, L, N, C]."
    #     assert list(blackbox_return['prediction'].shape)[:3] == [batch_size, length, num_nodes], \
    #         "The shape of the output is incorrect. Ensure it matches [B, L, N, C]."

    #     model_return = self.postprocessing(model_return)
    #     blackbox_return = self.postprocessing(blackbox_return)

    #     return model_return, blackbox_return


    def forward(self, data: Dict, epoch: int = None, iter_num: int = None, train: bool = True, **kwargs) -> Dict:
        """
        Performs the forward pass for training, validation, and testing.

        Args:
            data (Dict): A dictionary containing 'target' (future data) and 'inputs' (history data) (normalized by self.scaler).
            epoch (int, optional): Current epoch number. Defaults to None.
            iter_num (int, optional): Current iteration number. Defaults to None.
            train (bool, optional): Indicates whether the forward pass is for training. Defaults to True.

        Returns:
            Dict: A dictionary containing the keys:
                - 'inputs': Selected input features.
                - 'prediction': Model predictions.
                - 'target': Selected target features.

        Raises:
            AssertionError: If the shape of the model output does not match [B, L, N].
        """
        data = self.preprocessing(data)

        # Preprocess input data
        future_data, history_data = data['target'], data['inputs']
        history_data = self.to_running_device(
            history_data)  # Shape: [B, L, N, C]
        future_data = self.to_running_device(
            future_data)    # Shape: [B, L, N, C]
        batch_size, length, num_nodes, _ = future_data.shape

        # Select input features
        history_data = self.select_input_features(history_data)
        future_data_4_dec = self.select_input_features(future_data)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # ========== TRAINING vs VALIDATION/TEST FLOW ==========
        # During TRAINING: Use self.model normally (with gradients for backprop)
        # During VAL/TEST: Use GNN-Explainer to explain blackbox predictions
        
        if train:
            # ===== TRAINING MODE: Normal forward pass =====
            # Train self.model with gradients enabled
            
            # Forward through self.model (the trainable model)
            model_return = self.model(
                history_data=history_data,
                future_data=future_data_4_dec,
                batch_seen=iter_num,
                epoch=epoch,
                train=train
            )
            
            # Also get blackbox prediction for comparison (no grad needed)
            with torch.no_grad():
                if not hasattr(self, '_blackbox_loaded'):
                    checkpoint = torch.load('baselines/XAI/GWNet/blackbox.pt', map_location=device)
                    self.blackbox.load_state_dict(checkpoint['model_state_dict'])
                    # Use train mode always to enable gradient flow
                    # Parameters are frozen so they won't update
                    # torch.no_grad() is used when we don't need gradients
                    self.blackbox.train()
                    for param in self.blackbox.parameters():
                        param.requires_grad = False
                    self._blackbox_loaded = True
                
                blackbox_return = self.blackbox(
                    history_data=history_data,
                    future_data=future_data_4_dec,
                    batch_seen=iter_num,
                    epoch=epoch,
                    train=False
                )
        
        else:
            # ===== VALIDATION/TEST MODE: Use GNN-Explainer =====
            # Configuration for explanation
            top_k_spatial = 30
            top_k_temporal = 4
            # print(f"Iter: {iter_num}, Epoch: {epoch}, Select Important: {self.select_important}")
            
            # Load blackbox model checkpoint (only load once)
            if not hasattr(self, '_blackbox_loaded'):
                checkpoint = torch.load('baselines/XAI/GWNet/blackbox.pt', map_location=device)
                self.blackbox.load_state_dict(checkpoint['model_state_dict'])
                # Set to train mode to enable gradient flow (but parameters are frozen)
                self.blackbox.train()
                # Freeze blackbox parameters - they won't be updated
                for param in self.blackbox.parameters():
                    param.requires_grad = False
                self._blackbox_loaded = True
            
            # Convert history_data to [B, C, N, T] format for GNN-Explainer
            X_for_explainer = history_data.permute(0, 3, 2, 1)  # [B, L, N, C] -> [B, C, N, L]
            
            # Create a wrapper function for the blackbox model
            def blackbox_wrapper(x_input):
                """Wrapper to adapt input format for blackbox model"""
                # Permute input format for blackbox model
                # x_input should already have requires_grad=True from explainer
                x_reshaped = x_input.permute(0, 3, 2, 1)
                
                # Call blackbox model (parameters are frozen but gradients flow w.r.t. input)
                output = self.blackbox(
                    history_data=x_reshaped,
                    future_data=future_data_4_dec,
                    batch_seen=iter_num,
                    epoch=epoch,
                    train=False
                )
                if isinstance(output, dict):
                    pred = output.get('prediction', output)
                else:
                    pred = output
                
                # Ensure output has gradients enabled
                if isinstance(pred, torch.Tensor) and not pred.requires_grad:
                    # If output somehow lost gradients, re-enable them
                    pred = pred.requires_grad_(True)
                
                return pred
            
            # Run GNN-Explainer to learn spatial and temporal importance masks
            spatial_mask, temporal_mask, loss_history, explainer, top_spatial_indices, top_temporal_indices = calculate_GNNExplainer(
                X=X_for_explainer,
                model=blackbox_wrapper,
                adjacency_matrix=adj_mx,
                num_epochs=50,
                device=device,
                verbose=False,
                learning_rate=0.01,
                coeffs={
                    'pred': 1.0,
                    'spatial_size': 0.005,
                    'temporal_size': 0.005,
                    'spatial_ent': 0.1,
                    'temporal_ent': 0.1,
                    'lap': 0.1,
                },
                select_important=self.select_important,
                k_spatial=top_k_spatial,
                k_temporal=top_k_temporal
            )
            
            # print(f"Selected {len(top_spatial_indices)} spatial nodes, {len(top_temporal_indices)} temporal steps")
            
            # Create masked data based on GNN-Explainer results
            timestep = torch.zeros_like(X_for_explainer)  # [B, C, N, L]
            timestep[:, :, top_spatial_indices, :][:, :, :, top_temporal_indices] = \
                X_for_explainer[:, :, top_spatial_indices, :][:, :, :, top_temporal_indices]
            
            # For non-training phases, use only temporal features
            if not train:
                future_data_4_dec[..., 0] = torch.empty_like(future_data_4_dec[..., 0])

            # Forward pass with masked input
            with torch.no_grad():
                model_return = self.blackbox(
                    history_data=timestep.transpose(3,1),
                    future_data=future_data_4_dec,
                    batch_seen=iter_num,
                    epoch=epoch,
                    train=False
                )
                
                blackbox_return = self.blackbox(
                    history_data=history_data,
                    future_data=future_data_4_dec,
                    batch_seen=iter_num,
                    epoch=epoch,
                    train=False
                )

        # Parse model return
        # First handle blackbox_return to ensure it's a dict before using it as target
        if isinstance(blackbox_return, torch.Tensor):
            blackbox_return = {'prediction': blackbox_return}
        if 'inputs' not in blackbox_return:
            blackbox_return['inputs'] = self.select_target_features(history_data)
        if 'target' not in blackbox_return:
            blackbox_return['target'] = self.select_target_features(future_data)
        
        # Then handle model_return and set target to blackbox prediction for Fidelity
        if isinstance(model_return, torch.Tensor):
            model_return = {'prediction': model_return}
        if 'inputs' not in model_return:
            model_return['inputs'] = self.select_target_features(history_data)
        # IMPORTANT: For Fidelity metrics, target should be blackbox prediction!
        # This measures how close the masked prediction is to the original prediction
        if 'target' not in model_return:
            # Use blackbox prediction as target for Fidelity metric
            model_return['target'] = blackbox_return['prediction']

        # Ensure the output shape is correct
        assert list(model_return['prediction'].shape)[:3] == [batch_size, length, num_nodes], \
            "The shape of the output is incorrect. Ensure it matches [B, L, N, C]."
        assert list(blackbox_return['prediction'].shape)[:3] == [batch_size, length, num_nodes], \
            "The shape of the output is incorrect. Ensure it matches [B, L, N, C]."

        model_return = self.postprocessing(model_return)
        blackbox_return = self.postprocessing(blackbox_return)

        return model_return, blackbox_return


    def select_input_features(self, data: torch.Tensor) -> torch.Tensor:
        """
        Selects input features based on the forward features specified in the configuration.

        Args:
            data (torch.Tensor): Input history data with shape [B, L, N, C1].

        Returns:
            torch.Tensor: Data with selected features with shape [B, L, N, C2].
        """

        if self.forward_features is not None:
            data = data[:, :, :, self.forward_features]
        return data

    def select_target_features(self, data: torch.Tensor) -> torch.Tensor:
        """
        Selects target features based on the target features specified in the configuration.

        Args:
            data (torch.Tensor): Model prediction data with shape [B, L, N, C1].

        Returns:
            torch.Tensor: Data with selected target features and shape [B, L, N, C2].
        """

        data = data[:, :, :, self.target_features]
        return data

    def select_input_features_blackbox(self, data: torch.Tensor) -> torch.Tensor:
        """
        Selects input features based on the forward features specified in the configuration.

        Args:
            data (torch.Tensor): Input history data with shape [B, L, N, C1].

        Returns:
            torch.Tensor: Data with selected features with shape [B, L, N, C2].
        """

        if self.forward_features_blackbox is not None:
            data = data[:, :, :, self.forward_features_blackbox]
        return data

    def select_target_features(self, data: torch.Tensor) -> torch.Tensor:
        """
        Selects target features based on the target features specified in the configuration.

        Args:
            data (torch.Tensor): Model prediction data with shape [B, L, N, C1].

        Returns:
            torch.Tensor: Data with selected target features and shape [B, L, N, C2].
        """

        data = data[:, :, :, self.target_features_blackbox]
        return data

    def select_target_time_series(self, data: torch.Tensor) -> torch.Tensor:
        """
        Select target time series based on the target time series specified in the configuration.

        Args:
            data (torch.Tensor): Model prediction data with shape [B, L, N1, C].

        Returns:
            torch.Tensor: Data with selected target time series and shape [B, L, N2, C].
        """

        data = data[:, :, self.target_time_series, :]
        return data

    def select_target_time_series_blackbox(self, data: torch.Tensor) -> torch.Tensor:
        """
        Select target time series based on the target time series specified in the configuration.

        Args:
            data (torch.Tensor): Model prediction data with shape [B, L, N1, C].

        Returns:
            torch.Tensor: Data with selected target time series and shape [B, L, N2, C].
        """

        data = data[:, :, self.target_time_series_blackbox, :]
        return data
