# --- vectorized_engine.py ---
# Motor completamente vectorizado con técnicas de paralelización

import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from functools import lru_cache
import time
from numba import jit, prange
import pyarrow.parquet as pq
import polars as pl  # DataFrame library más rápida que pandas

class VectorizedDataProcessor:
    """
    Procesador de datos completamente vectorizado usando Polars y Numba
    """

    def __init__(self):
        self.use_multiprocessing = True
        self.chunk_size = 10000

    def load_data_vectorized(self, file_path):
        """
        Carga datos usando Polars para máxima velocidad
        """
        try:
            # Usar Polars para carga ultra rápida
            df = pl.read_parquet(file_path.replace('.feather', '.parquet'))

            # Convertir a pandas para compatibilidad con código existente
            return df.to_pandas()

        except:
            # Fallback a pandas
            return pd.read_feather(file_path)

    def process_chunks_parallel(self, data_chunk):
        """
        Procesa chunks de datos en paralelo
        """
        # Vectorizar operaciones de timestamp
        data_chunk['Timestamp'] = pd.to_datetime(data_chunk['Timestamp'], cache=True)

        # Vectorizar cálculos de precio y volumen
        if 'Price' in data_chunk.columns:
            data_chunk['Price'] = pd.to_numeric(data_chunk['Price'], errors='coerce')
        if 'Volume' in data_chunk.columns:
            data_chunk['Volume'] = pd.to_numeric(data_chunk['Volume'], errors='coerce')

        return data_chunk

    def parallel_preprocessing(self, df):
        """
        Preprocesamiento paralelo usando múltiples cores
        """
        if not self.use_multiprocessing:
            return self.process_chunks_parallel(df)

        # Dividir en chunks
        chunks = [df[i:i+self.chunk_size] for i in range(0, len(df), self.chunk_size)]

        # Procesar en paralelo
        with ThreadPoolExecutor(max_workers=mp.cpu_count()) as executor:
            processed_chunks = list(executor.map(self.process_chunks_parallel, chunks))

        # Combinar resultados
        return pd.concat(processed_chunks, ignore_index=True)

@jit(nopython=True, parallel=True)
def calculate_deltas_vectorized(prices, volumes, window_size=100):
    """
    Cálculo de deltas completamente vectorizado con Numba
    """
    n = len(prices)
    deltas = np.zeros(n)

    for i in prange(window_size, n):
        # Calcular delta en la ventana
        window_volumes = volumes[i-window_size:i]

        # Simplificar: asumir que primeros 50% son compra, 50% venta
        buy_volume = window_volumes[:len(window_volumes)//2].sum()
        sell_volume = window_volumes[len(window_volumes)//2:].sum()

        deltas[i] = buy_volume - sell_volume

    return deltas

@jit(nopython=True)
def fast_sl_tp_check(price, entry_price, sl, tp, position_type):
    """
    Verificación ultra rápida de SL/TP compilada
    """
    if position_type == 'BUY':
        if price >= tp:
            return 'TAKE_PROFIT'
        elif price <= sl:
            return 'STOP_LOSS'
    elif position_type == 'SELL_SHORT':
        if price <= tp:
            return 'TAKE_PROFIT'
        elif price >= sl:
            return 'STOP_LOSS'

    return None

class CacheManager:
    """
    Gestor de caché LRU para métricas calculadas
    """

    def __init__(self, max_size=1000):
        self.max_size = max_size
        self._cache = {}
        self._access_times = {}
        self._current_time = 0

    def get(self, key):
        """
        Obtiene valor de caché
        """
        if key in self._cache:
            self._access_times[key] = self._current_time
            self._current_time += 1
            return self._cache[key]
        return None

    def put(self, key, value):
        """
        Almacena valor en caché con política LRU
        """
        if len(self._cache) >= self.max_size:
            # Eliminar menos usado recientemente
            lru_key = min(self._access_times.keys(), key=self._access_times.get)
            del self._cache[lru_key]
            del self._access_times[lru_key]

        self._cache[key] = value
        self._access_times[key] = self._current_time
        self._current_time += 1

class UltraVectorizedMetrics:
    """
    Métricas calculadas completamente vectorizadas
    """

    def __init__(self, cache_size=500):
        self.cache = CacheManager(cache_size)
        self.precomputed_indicators = {}

    def compute_batch_metrics(self, prices_df, target_levels):
        """
        Calcula métricas para un batch completo de datos
        """
        # Vectorizar cálculos para todos los niveles
        results = {}

        for level in target_levels:
            cache_key = f"level_{level}_{len(prices_df)}"
            cached_result = self.cache.get(cache_key)

            if cached_result is not None:
                results[level] = cached_result
                continue

            # Cálculo vectorizado
            level_mask = np.abs(prices_df['Price'].values - level) < 2.0  # 2 ticks range
            level_data = prices_df[level_mask]

            if len(level_data) > 0:
                # Cálculos vectorizados
                metrics = {
                    'volume_at_level': level_data['Volume'].sum(),
                    'price_change': level_data['Price'].iloc[-1] - level_data['Price'].iloc[0] if len(level_data) > 1 else 0,
                    'tick_count': len(level_data),
                    'avg_volume': level_data['Volume'].mean(),
                    'level_strength': self._calculate_level_strength(level_data, level)
                }

                results[level] = metrics
                self.cache.put(cache_key, metrics)

        return results

    def _calculate_level_strength(self, level_data, target_level):
        """
        Calcula fuerza del nivel de forma vectorizada
        """
        if len(level_data) == 0:
            return 0.0

        # Vectorizar cálculo de fuerza
        price_distances = np.abs(level_data['Price'].values - target_level)
        volume_weights = level_data['Volume'].values

        # Ponderar volumen por cercanía al nivel exacto
        weighted_volume = np.sum(volume_weights / (1 + price_distances))

        return weighted_volume

def create_high_performance_pipeline():
    """
    Crea pipeline completo de alto rendimiento
    """
    return {
        'data_processor': VectorizedDataProcessor(),
        'metrics_calculator': UltraVectorizedMetrics(),
        'cache_manager': CacheManager()
    }

# Función de benchmarking
def benchmark_optimizations():
    """
    Compara rendimiento de diferentes optimizaciones
    """
    print("🔬 Benchmark de optimizaciones...")

    # Datos de prueba
    n = 100000
    prices = np.random.normal(100, 1, n)
    volumes = np.random.exponential(10, n)

    # Test 1: Numba vs Python puro
    start = time.time()
    deltas_numba = calculate_deltas_vectorized(prices, volumes)
    time_numba = time.time() - start

    # Test 2: Polars vs Pandas
    test_data = pd.DataFrame({
        'Price': prices,
        'Volume': volumes,
        'Timestamp': pd.date_range('2024-01-01', periods=n, freq='ms')
    })

    start = time.time()
    polars_df = pl.from_pandas(test_data)
    result_polars = polars_df.group_by(['Price']).agg([
        pl.sum('Volume').alias('total_volume')
    ])
    time_polars = time.time() - start

    print(f"⚡ Numba deltas: {time_numba:.4f}s")
    print(f"⚡ Polars groupby: {time_polars:.4f}s")

    return {
        'numba_speedup': n / time_numba if time_numba > 0 else float('inf'),
        'polars_speedup': n / time_polars if time_polars > 0 else float('inf')
    }

if __name__ == "__main__":
    benchmark_optimizations()