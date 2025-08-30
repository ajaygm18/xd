"""
Ensemble Empirical Mode Decomposition (EEMD) implementation
For noise reduction in stock price time series as per PMC10963254
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
import logging
from PyEMD import EEMD
from config.settings import EEMD_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EEMDDecomposer:
    """
    Implements Ensemble Empirical Mode Decomposition for noise reduction
    """
    
    def __init__(self, trials: int = None, noise_width: float = None, quick_mode: bool = None, skip_eemd: bool = None):
        """
        Initialize EEMD decomposer
        
        Args:
            trials: Number of trials for ensemble
            noise_width: Standard deviation of Gaussian noise
            quick_mode: Use quick mode for faster processing (fewer trials)
            skip_eemd: Skip EEMD filtering entirely (ultra-fast for development)
        """
        self.skip_eemd = skip_eemd if skip_eemd is not None else EEMD_CONFIG['skip_eemd']
        self.quick_mode = quick_mode if quick_mode is not None else EEMD_CONFIG['quick_mode']
        
        if self.skip_eemd:
            logger.info("⚡⚡⚡ EEMD SKIP MODE: No filtering applied (ultra-fast!)")
            self.trials = None
            self.noise_width = None
            self.eemd = None
        elif self.quick_mode:
            self.trials = trials or EEMD_CONFIG['quick_trials']
            self.noise_width = noise_width or EEMD_CONFIG['quick_noise_width']
            logger.info(f"🚀 EEMD Quick Mode enabled: {self.trials} trials (much faster!)")
            self.eemd = EEMD(trials=self.trials, noise_width=self.noise_width)
        else:
            self.trials = trials or EEMD_CONFIG['trials']
            self.noise_width = noise_width or EEMD_CONFIG['noise_width']
            logger.info(f"🐌 EEMD Full Mode: {self.trials} trials (slower but more accurate)")
            self.eemd = EEMD(trials=self.trials, noise_width=self.noise_width)
        
    def calculate_sample_entropy(self, data: np.ndarray, m: int = 2, r: float = None) -> float:
        """
        Calculate Sample Entropy (SaEn) of a time series
        
        Args:
            data: Input time series
            m: Pattern length
            r: Tolerance for matching (default: 0.2 * std)
            
        Returns:
            Sample entropy value
        """
        if r is None:
            r = 0.2 * np.std(data)
        
        N = len(data)
        
        def _maxdist(xi, xj, m):
            return max([abs(ua - va) for ua, va in zip(xi, xj)])
        
        def _phi(m):
            x = np.array([data[i:i + m] for i in range(N - m + 1)])
            C = np.zeros(N - m + 1)
            
            for i in range(N - m + 1):
                template_i = x[i]
                for j in range(N - m + 1):
                    if i != j:
                        if _maxdist(template_i, x[j], m) <= r:
                            C[i] += 1.0
            
            # Add small epsilon to avoid log(0)
            C_safe = np.maximum(C, 1e-10)
            phi = np.mean(np.log(C_safe / (N - m)))
            return phi
        
        try:
            phi_m = _phi(m)
            phi_m1 = _phi(m + 1)
            
            # Check for invalid values
            if np.isnan(phi_m) or np.isnan(phi_m1) or np.isinf(phi_m) or np.isinf(phi_m1):
                return 0.0  # Return 0 for invalid calculations
            
            return phi_m - phi_m1
        except:
            return 0.0  # Return 0 if calculation fails
    
    def decompose_series(self, series: pd.Series) -> Tuple[np.ndarray, List[float], int]:
        """
        Decompose time series using EEMD
        
        Args:
            series: Input time series
            
        Returns:
            Tuple of (IMFs array, sample entropies, highest entropy index)
        """
        try:
            logger.info(f"Starting EEMD decomposition with {self.trials} trials")
            
            # Convert to numpy array
            data = series.values.astype(np.float64)
            
            # Remove any NaN or infinite values
            if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                logger.warning("Found NaN or infinite values, interpolating...")
                data = pd.Series(data).interpolate().bfill().ffill().values
            
            # Perform EEMD decomposition
            imfs = self.eemd(data)
            
            # Calculate sample entropy for each IMF
            sample_entropies = []
            for i, imf in enumerate(imfs):
                entropy = self.calculate_sample_entropy(imf)
                sample_entropies.append(entropy)
                logger.info(f"IMF {i+1} Sample Entropy: {entropy:.4f}")
            
            # Find IMF with highest sample entropy (most complex/noisy component)
            highest_entropy_idx = np.argmax(sample_entropies)
            
            logger.info(f"Decomposition completed. {len(imfs)} IMFs generated.")
            logger.info(f"Highest entropy IMF: {highest_entropy_idx + 1} (entropy: {sample_entropies[highest_entropy_idx]:.4f})")
            
            return imfs, sample_entropies, highest_entropy_idx
            
        except Exception as e:
            logger.error(f"Error in EEMD decomposition: {str(e)}")
            raise
    
    def filter_series(self, series: pd.Series) -> Tuple[pd.Series, dict]:
        """
        Filter time series by removing the highest entropy IMF component
        
        Args:
            series: Input time series
            
        Returns:
            Tuple of (filtered series, decomposition info)
        """
        try:
            # Skip EEMD filtering if in skip mode
            if self.skip_eemd:
                logger.info("⚡⚡⚡ Skipping EEMD filtering - using original data")
                filtered_series = series.copy()
                filtered_series.name = f"{series.name}_filtered"
                decomp_info = {
                    'num_imfs': 0,
                    'sample_entropies': [],
                    'removed_imf_index': None,
                    'removed_imf_entropy': 0,
                    'noise_reduction_percentage': 0,
                    'skip_mode': True
                }
                return filtered_series, decomp_info
            
            # Normal EEMD filtering
            imfs, entropies, highest_entropy_idx = self.decompose_series(series)
            
            # Remove the highest entropy component (most noisy)
            filtered_data = series.values - imfs[highest_entropy_idx]
            filtered_series = pd.Series(filtered_data, index=series.index, name=f"{series.name}_filtered")
            
            # Prepare decomposition info
            decomp_info = {
                'num_imfs': len(imfs),
                'sample_entropies': entropies,
                'removed_imf_index': highest_entropy_idx,
                'removed_imf_entropy': entropies[highest_entropy_idx],
                'noise_reduction_percentage': (np.var(imfs[highest_entropy_idx]) / np.var(series.values)) * 100
            }
            
            logger.info(f"Filtered series created. Noise reduction: {decomp_info['noise_reduction_percentage']:.2f}%")
            
            return filtered_series, decomp_info
            
        except Exception as e:
            logger.error(f"Error in series filtering: {str(e)}")
            raise
    
    def validate_decomposition(self, original: pd.Series, imfs: np.ndarray) -> dict:
        """
        Validate EEMD decomposition by checking reconstruction error
        
        Args:
            original: Original time series
            imfs: Array of IMFs
            
        Returns:
            Validation metrics
        """
        try:
            # Reconstruct signal from IMFs
            reconstructed = np.sum(imfs, axis=0)
            
            # Calculate reconstruction error
            mse = np.mean((original.values - reconstructed) ** 2)
            mae = np.mean(np.abs(original.values - reconstructed))
            correlation = np.corrcoef(original.values, reconstructed)[0, 1]
            
            validation_metrics = {
                'mse': mse,
                'mae': mae,
                'correlation': correlation,
                'is_valid': mse < 1e-6 and correlation > 0.99  # Tight thresholds for good decomposition
            }
            
            if validation_metrics['is_valid']:
                logger.info("EEMD decomposition validation passed")
            else:
                logger.warning(f"EEMD decomposition validation failed. MSE: {mse}, Correlation: {correlation}")
            
            return validation_metrics
            
        except Exception as e:
            logger.error(f"Error in decomposition validation: {str(e)}")
            return {'is_valid': False, 'error': str(e)}

def apply_eemd_filtering(data_dict: dict, quick_mode: bool = None, skip_eemd: bool = None) -> Tuple[dict, dict]:
    """
    Apply EEMD filtering to all stock indices
    
    Args:
        data_dict: Dictionary mapping index names to DataFrames
        quick_mode: Use quick mode for faster processing
        skip_eemd: Skip EEMD filtering entirely for ultra-fast processing
        
    Returns:
        Tuple of (filtered_data_dict, decomposition_info_dict)
    """
    decomposer = EEMDDecomposer(quick_mode=quick_mode, skip_eemd=skip_eemd)
    filtered_data = {}
    decomposition_info = {}
    
    for name, data in data_dict.items():
        try:
            logger.info(f"Applying EEMD filtering to {name}")
            
            # Filter the closing price series
            close_series = data['Close']
            filtered_close, decomp_info = decomposer.filter_series(close_series)
            
            # Create new dataframe with filtered close price
            filtered_df = data.copy()
            filtered_df['Close_Filtered'] = filtered_close
            
            filtered_data[name] = filtered_df
            decomposition_info[name] = decomp_info
            
            logger.info(f"EEMD filtering completed for {name}")
            
        except Exception as e:
            logger.error(f"Failed to apply EEMD filtering for {name}: {str(e)}")
            # If filtering fails, use original data
            filtered_data[name] = data.copy()
            filtered_data[name]['Close_Filtered'] = data['Close']
            decomposition_info[name] = {'error': str(e)}
    
    return filtered_data, decomposition_info

if __name__ == "__main__":
    # Test EEMD decomposition
    from data.data_loader import load_stock_data
    
    data, _ = load_stock_data()
    filtered_data, decomp_info = apply_eemd_filtering(data)
    
    print("EEMD filtering completed!")
    for name, info in decomp_info.items():
        if 'error' not in info:
            print(f"{name}: {info['num_imfs']} IMFs, {info['noise_reduction_percentage']:.2f}% noise reduction")
        else:
            print(f"{name}: Error - {info['error']}")
