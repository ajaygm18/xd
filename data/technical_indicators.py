"""
Technical indicators calculation module
Implements all 40 technical indicators using TA-Lib library
"""

import pandas as pd
import numpy as np
import talib
from typing import Dict, List
import logging
from config.settings import TECHNICAL_INDICATORS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TechnicalIndicatorsCalculator:
    """
    Calculates technical indicators for stock market data using TA-Lib
    """
    
    def __init__(self):
        self.indicators = TECHNICAL_INDICATORS
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all technical indicators for given OHLCV data using TA-Lib
        
        Args:
            data: DataFrame with OHLCV columns
            
        Returns:
            DataFrame with all technical indicators
        """
        try:
            # Convert to numpy arrays for TA-Lib
            high = data['High'].astype(np.float64).values
            low = data['Low'].astype(np.float64).values
            close = data['Close'].astype(np.float64).values
            open_price = data['Open'].astype(np.float64).values
            volume = data['Volume'].astype(np.float64).values
            
            indicators_data = {}
            
            # Overlap Studies
            indicators_data['SMA'] = talib.SMA(close, timeperiod=20)
            indicators_data['EMA'] = talib.EMA(close, timeperiod=20)
            indicators_data['WMA'] = talib.WMA(close, timeperiod=20)
            indicators_data['DEMA'] = talib.DEMA(close, timeperiod=20)
            indicators_data['TEMA'] = talib.TEMA(close, timeperiod=20)
            indicators_data['TRIMA'] = talib.TRIMA(close, timeperiod=20)
            indicators_data['KAMA'] = talib.KAMA(close, timeperiod=30)
            indicators_data['MAMA'], _ = talib.MAMA(close)
            indicators_data['T3'] = talib.T3(close, timeperiod=5)
            
            # Price Transform
            indicators_data['MEDPRICE'] = talib.MEDPRICE(high, low)
            indicators_data['TYPPRICE'] = talib.TYPPRICE(high, low, close)
            indicators_data['WCLPRICE'] = talib.WCLPRICE(high, low, close)
            indicators_data['MIDPRICE'] = talib.MIDPRICE(high, low, timeperiod=14)
            
            # Bollinger Bands
            indicators_data['BBANDS'], _, _ = talib.BBANDS(close, timeperiod=20)
            
            # Parabolic SAR
            indicators_data['SAR'] = talib.SAR(high, low)
            
            # Volume Indicators
            indicators_data['AD'] = talib.AD(high, low, close, volume)
            indicators_data['ADOSC'] = talib.ADOSC(high, low, close, volume)
            indicators_data['OBV'] = talib.OBV(close, volume)
            
            # Momentum Indicators
            indicators_data['RSI'] = talib.RSI(close, timeperiod=14)
            indicators_data['MACD'], _, _ = talib.MACD(close)
            indicators_data['CCI'] = talib.CCI(high, low, close, timeperiod=20)
            indicators_data['WILLR'] = talib.WILLR(high, low, close, timeperiod=14)
            indicators_data['STOCH'], _ = talib.STOCH(high, low, close)
            indicators_data['MOM'] = talib.MOM(close, timeperiod=10)
            indicators_data['ROC'] = talib.ROC(close, timeperiod=10)
            
            # Directional Movement
            indicators_data['ADX'] = talib.ADX(high, low, close, timeperiod=14)
            indicators_data['ADXR'] = talib.ADXR(high, low, close, timeperiod=14)
            indicators_data['PLUS_DI'] = talib.PLUS_DI(high, low, close, timeperiod=14)
            indicators_data['MINUS_DI'] = talib.MINUS_DI(high, low, close, timeperiod=14)
            indicators_data['DX'] = talib.DX(high, low, close, timeperiod=14)
            
            # AROON
            aroon_up, aroon_down = talib.AROON(high, low, timeperiod=14)
            indicators_data['AROON'] = aroon_up
            indicators_data['AROONOSC'] = talib.AROONOSC(high, low, timeperiod=14)
            
            # Balance of Power
            indicators_data['BOP'] = talib.BOP(open_price, high, low, close)
            
            # Money Flow Index
            indicators_data['MFI'] = talib.MFI(high, low, close, volume, timeperiod=14)
            
            # Ultimate Oscillator
            indicators_data['ULTOSC'] = talib.ULTOSC(high, low, close)
            
            # Price Oscillators
            indicators_data['APO'] = talib.APO(close)
            indicators_data['PPO'] = talib.PPO(close)
            
            # Chande Momentum Oscillator
            indicators_data['CMO'] = talib.CMO(close, timeperiod=14)
            
            # Stochastic RSI
            stochrsi_k, stochrsi_d = talib.STOCHRSI(close, timeperiod=14)
            indicators_data['STOCHRSI'] = stochrsi_k
            
            # Log Return (custom calculation)
            indicators_data['LOG_RETURN'] = np.log(close / np.roll(close, 1))
            indicators_data['LOG_RETURN'][0] = 0
            
            # Create DataFrame
            indicators_df = pd.DataFrame(indicators_data, index=data.index)
            
            # Handle NaN values by forward filling and then backward filling
            indicators_df = indicators_df.ffill().bfill()
            
            logger.info(f"Calculated {len(indicators_df.columns)} technical indicators using TA-Lib")
            return indicators_df
            
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {str(e)}")
            raise
    
    def get_indicator_descriptions(self) -> Dict[str, str]:
        """
        Get descriptions for all technical indicators
        
        Returns:
            Dictionary mapping indicator names to descriptions
        """
        descriptions = {
            'BBANDS': 'Bollinger Bands - volatility indicator',
            'WMA': 'Weighted Moving Average',
            'EMA': 'Exponential Moving Average',
            'DEMA': 'Double Exponential Moving Average',
            'KAMA': 'Kaufman Adaptive Moving Average',
            'MAMA': 'MESA Adaptive Moving Average',
            'MIDPRICE': 'Midpoint Price over period',
            'SAR': 'Parabolic Stop and Reverse',
            'SMA': 'Simple Moving Average',
            'T3': 'Triple Exponential Moving Average',
            'TEMA': 'Triple Exponential Moving Average',
            'TRIMA': 'Triangular Moving Average',
            'AD': 'Accumulation/Distribution Line',
            'ADOSC': 'Accumulation/Distribution Oscillator',
            'OBV': 'On Balance Volume',
            'MEDPRICE': 'Median Price',
            'TYPPRICE': 'Typical Price',
            'WCLPRICE': 'Weighted Close Price',
            'ADX': 'Average Directional Movement Index',
            'ADXR': 'Average Directional Movement Index Rating',
            'APO': 'Absolute Price Oscillator',
            'AROON': 'Aroon',
            'AROONOSC': 'Aroon Oscillator',
            'BOP': 'Balance Of Power',
            'CCI': 'Commodity Channel Index',
            'CMO': 'Chande Momentum Oscillator',
            'DX': 'Directional Movement Index',
            'MACD': 'Moving Average Convergence/Divergence',
            'MFI': 'Money Flow Index',
            'MINUS_DI': 'Minus Directional Indicator',
            'MOM': 'Momentum',
            'PLUS_DI': 'Plus Directional Indicator',
            'LOG_RETURN': 'Logarithmic Return',
            'PPO': 'Percentage Price Oscillator',
            'ROC': 'Rate of change',
            'RSI': 'Relative Strength Index',
            'STOCH': 'Stochastic',
            'STOCHRSI': 'Stochastic Relative Strength Index',
            'ULTOSC': 'Ultimate Oscillator',
            'WILLR': 'Williams %R'
        }
        return descriptions
    
    def validate_indicators(self, indicators_df: pd.DataFrame) -> Dict[str, bool]:
        """
        Validate calculated indicators
        
        Args:
            indicators_df: DataFrame with calculated indicators
            
        Returns:
            Dictionary mapping indicator names to validation status
        """
        validation_results = {}
        
        for indicator in indicators_df.columns:
            is_valid = True
            issues = []
            
            # Check for all NaN values
            if indicators_df[indicator].isna().all():
                issues.append("All values are NaN")
                is_valid = False
            
            # Check for infinite values
            if np.isinf(indicators_df[indicator]).any():
                issues.append("Contains infinite values")
                is_valid = False
            
            # Check for excessive NaN values (more than 50%)
            nan_percentage = indicators_df[indicator].isna().mean()
            if nan_percentage > 0.5:
                issues.append(f"High NaN percentage: {nan_percentage:.2%}")
                is_valid = False
            
            validation_results[indicator] = {
                'is_valid': is_valid,
                'issues': issues,
                'nan_percentage': nan_percentage
            }
            
            if issues:
                logger.warning(f"Validation issues for {indicator}: {', '.join(issues)}")
        
        return validation_results

def calculate_technical_indicators(data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Calculate technical indicators for all stock indices using TA-Lib
    
    Args:
        data_dict: Dictionary mapping index names to OHLCV DataFrames
        
    Returns:
        Dictionary mapping index names to technical indicators DataFrames
    """
    calculator = TechnicalIndicatorsCalculator()
    indicators_dict = {}
    
    for name, data in data_dict.items():
        try:
            logger.info(f"Calculating technical indicators for {name}")
            indicators = calculator.calculate_indicators(data)
            validation = calculator.validate_indicators(indicators)
            
            # Log validation summary
            valid_count = sum(1 for v in validation.values() if v['is_valid'])
            total_count = len(validation)
            logger.info(f"Technical indicators for {name}: {valid_count}/{total_count} passed validation")
            
            indicators_dict[name] = indicators
            
        except Exception as e:
            logger.error(f"Failed to calculate indicators for {name}: {str(e)}")
            continue
    
    return indicators_dict

if __name__ == "__main__":
    # Test technical indicators calculation
    from data.data_loader import load_stock_data
    
    data, _ = load_stock_data()
    indicators = calculate_technical_indicators(data)
    
    print("Technical indicators calculation completed!")
    for name, indicators_df in indicators.items():
        print(f"{name}: {len(indicators_df.columns)} indicators calculated")