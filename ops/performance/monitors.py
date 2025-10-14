"""
Core performance monitoring tools.
Provides classes and decorators for tracking execution metrics in quantitative analysis.
"""

import time
import psutil
import functools
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
import logging
from contextlib import contextmanager

@dataclass
class PerformanceMetrics:
    """Container for performance metrics with finance-specific additions."""
    
    # Time metrics
    total_time: float = 0.0
    operation_times: Dict[str, float] = None
    
    # Memory metrics
    peak_memory_mb: float = 0.0
    start_memory_mb: float = 0.0
    end_memory_mb: float = 0.0
    
    # Computation metrics
    n_samples: int = 0
    n_features: int = 0
    data_size_mb: float = 0.0
    
    # Factor model specific
    cv_iterations: int = 0
    convergence_iterations: Dict[str, int] = None
    model_sizes: Dict[str, int] = None
    
    # Additional metrics
    additional_metrics: Dict[str, Any] = None

    def __post_init__(self):
        """Initialize mutable defaults."""
        self.operation_times = {}
        self.additional_metrics = {}
        self.convergence_iterations = {}
        self.model_sizes = {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary format."""
        return {
            'timing': {
                'total_seconds': self.total_time,
                'operation_breakdown': self.operation_times
            },
            'memory': {
                'peak_mb': self.peak_memory_mb,
                'net_change_mb': self.end_memory_mb - self.start_memory_mb
            },
            'computation': {
                'samples': self.n_samples,
                'features': self.n_features,
                'data_size_mb': self.data_size_mb
            },
            'model_metrics': {
                'cv_iterations': self.cv_iterations,
                'convergence_iterations': self.convergence_iterations,
                'model_sizes': self.model_sizes
            },
            'additional': self.additional_metrics
        }


class PerformanceMonitor:
    """
    Performance monitoring context manager and decorator.
    Tracks execution time, memory usage, and computational metrics.
    """
    
    def __init__(self, operation_name: str, logger: Optional[logging.Logger] = None):
        """
        Initialize performance monitor.
        
        Parameters:
        -----------
        operation_name : str
            Name of the operation being monitored
        logger : Optional[logging.Logger]
            Logger instance for output. If None, creates a new logger.
        """
        self.operation_name = operation_name
        self.logger = logger or logging.getLogger(__name__)
        self.metrics = PerformanceMetrics()
        self._start_time = None
        self._start_memory = None
    
    @staticmethod
    def get_memory_mb() -> float:
        """Get current memory usage in MB."""
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)
    
    def __enter__(self):
        """Start monitoring on context enter."""
        self._start_time = time.time()
        self._start_memory = self.get_memory_mb()
        self.metrics.start_memory_mb = self._start_memory
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """End monitoring on context exit."""
        end_time = time.time()
        end_memory = self.get_memory_mb()
        
        self.metrics.total_time = end_time - self._start_time
        self.metrics.end_memory_mb = end_memory
        self.metrics.peak_memory_mb = max(self._start_memory, end_memory)
        
        self._log_metrics()
    
    def _log_metrics(self):
        """Log collected performance metrics."""
        self.logger.info(f"\n=== Performance Report: {self.operation_name} ===")
        
        # Time metrics
        self.logger.info(f"\nTiming:")
        self.logger.info(f"Total execution time: {self.metrics.total_time:.2f} seconds")
        if self.metrics.operation_times:
            self.logger.info("\nOperation Breakdown:")
            for op, time_taken in self.metrics.operation_times.items():
                self.logger.info(f"  {op}: {time_taken:.2f} seconds")
        
        # Memory metrics
        self.logger.info(f"\nMemory Usage:")
        self.logger.info(f"Peak memory: {self.metrics.peak_memory_mb:.1f} MB")
        self.logger.info(f"Net memory change: {self.metrics.end_memory_mb - self.metrics.start_memory_mb:.1f} MB")
        
        # Computation metrics
        if self.metrics.n_samples > 0:
            self.logger.info(f"\nComputation Scale:")
            self.logger.info(f"Samples processed: {self.metrics.n_samples:,}")
            self.logger.info(f"Features: {self.metrics.n_features}")
            
        # Model metrics
        if self.metrics.cv_iterations > 0:
            self.logger.info(f"\nModel Metrics:")
            self.logger.info(f"Cross-validation iterations: {self.metrics.cv_iterations}")
            if self.metrics.convergence_iterations:
                self.logger.info("\nConvergence Information:")
                for model, iters in self.metrics.convergence_iterations.items():
                    self.logger.info(f"  {model}: {iters} iterations")
        
        # Additional metrics
        if self.metrics.additional_metrics:
            self.logger.info("\nAdditional Metrics:")
            for metric, value in self.metrics.additional_metrics.items():
                self.logger.info(f"  {metric}: {value}")
    
    @contextmanager
    def track_operation(self, operation_name: str):
        """
        Context manager to track time for a specific operation.
        
        Parameters:
        -----------
        operation_name : str
            Name of the operation to track
        """
        start = time.time()
        yield
        duration = time.time() - start
        self.metrics.operation_times[operation_name] = duration
    
    def add_metric(self, name: str, value: Any):
        """
        Add a custom metric to track.
        
        Parameters:
        -----------
        name : str
            Name of the metric
        value : Any
            Value of the metric
        """
        self.metrics.additional_metrics[name] = value
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get a structured summary of all performance metrics.
        
        Returns:
        --------
        Dict[str, Any]
            Dictionary containing all metrics organized by category
        """
        return {
            'timing': {
                'total_seconds': self.metrics.total_time,
                'operation_breakdown': self.metrics.operation_times,
                'avg_time_per_sample': self.metrics.total_time / self.metrics.n_samples if self.metrics.n_samples else None
            },
            'memory': {
                'peak_mb': self.metrics.peak_memory_mb,
                'start_mb': self.metrics.start_memory_mb,
                'end_mb': self.metrics.end_memory_mb,
                'net_change_mb': self.metrics.end_memory_mb - self.metrics.start_memory_mb
            },
            'computation': {
                'n_samples': self.metrics.n_samples,
                'n_features': self.metrics.n_features,
                'data_size_mb': self.metrics.data_size_mb
            },
            'model': {
                'cv_iterations': self.metrics.cv_iterations,
                'convergence': self.metrics.convergence_iterations,
                'model_sizes': self.metrics.model_sizes
            },
            'additional_metrics': self.metrics.additional_metrics
        }


def monitor_performance(operation_name: str):
    """
    Decorator for monitoring function performance.
    
    Parameters:
    -----------
    operation_name : str
        Name of the operation to monitor
    
    Returns:
    --------
    decorator : callable
        Function decorator that adds performance monitoring
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with PerformanceMonitor(operation_name) as monitor:
                result = func(*args, **kwargs, performance_monitor=monitor)
                return result
        return wrapper
    return decorator