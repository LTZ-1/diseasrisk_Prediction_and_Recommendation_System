"""
Advanced Error Analysis Module for Disease Risk Prediction Models
Comprehensive analysis of model misclassifications and prediction errors
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import learning_curve
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class AdvancedErrorAnalyzer:
    """
    Advanced error analysis for disease risk prediction models.
    """
    
    def __init__(self):
        self.error_analysis_results = {}
        self.error_patterns = {}
    
    def analyze_misclassifications(self, y_true: np.array, y_pred: np.array, 
                                 y_prob: np.array, X_test: pd.DataFrame,
                                 feature_names: List[str] = None) -> Dict[str, Any]:
        """
        Comprehensive analysis of misclassifications.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities
            X_test: Test features
            feature_names: Names of features
            
        Returns:
            Dictionary with misclassification analysis
        """
        results = {}
        
        # Identify misclassified samples
        misclassified_mask = y_true != y_pred
        misclassified_indices = np.where(misclassified_mask)[0]
        
        # False Positives and False Negatives
        fp_mask = (y_true == 0) & (y_pred == 1)
        fn_mask = (y_true == 1) & (y_pred == 0)
        
        fp_indices = np.where(fp_mask)[0]
        fn_indices = np.where(fn_mask)[0]
        
        results['misclassification_summary'] = {
            'total_samples': len(y_true),
            'misclassified_count': len(misclassified_indices),
            'misclassification_rate': len(misclassified_indices) / len(y_true),
            'false_positives': len(fp_indices),
            'false_negatives': len(fn_indices),
            'fp_rate': len(fp_indices) / np.sum(y_true == 0),
            'fn_rate': len(fn_indices) / np.sum(y_true == 1)
        }
        
        # Analyze probability distributions for errors
        results['probability_analysis'] = self._analyze_error_probabilities(
            y_true, y_pred, y_prob, fp_indices, fn_indices
        )
        
        # Analyze feature patterns in misclassifications
        if feature_names is not None and len(X_test) > 0:
            results['feature_analysis'] = self._analyze_error_features(
                X_test, y_true, y_pred, misclassified_indices, 
                fp_indices, fn_indices, feature_names
            )
        
        # Error severity analysis
        results['severity_analysis'] = self._analyze_error_severity(
            y_true, y_pred, y_prob, fp_indices, fn_indices
        )
        
        # Confidence analysis
        results['confidence_analysis'] = self._analyze_prediction_confidence(
            y_true, y_pred, y_prob, misclassified_indices, fp_indices, fn_indices
        )
        
        self.error_analysis_results['misclassifications'] = results
        return results
    
    def _analyze_error_probabilities(self, y_true: np.array, y_pred: np.array, 
                                   y_prob: np.array, fp_indices: np.array, 
                                   fn_indices: np.array) -> Dict[str, Any]:
        """Analyze probability distributions for different error types."""
        
        # Probabilities for different groups
        correct_probs = y_prob[y_true == y_pred]
        fp_probs = y_prob[fp_indices]
        fn_probs = y_prob[fn_indices]
        
        analysis = {
            'correct_predictions': {
                'mean_probability': np.mean(correct_probs),
                'std_probability': np.std(correct_probs),
                'min_probability': np.min(correct_probs),
                'max_probability': np.max(correct_probs)
            },
            'false_positives': {
                'mean_probability': np.mean(fp_probs),
                'std_probability': np.std(fp_probs),
                'min_probability': np.min(fp_probs),
                'max_probability': np.max(fp_probs)
            },
            'false_negatives': {
                'mean_probability': np.mean(fn_probs),
                'std_probability': np.std(fn_probs),
                'min_probability': np.min(fn_probs),
                'max_probability': np.max(fn_probs)
            }
        }
        
        # Probability thresholds analysis
        thresholds = np.arange(0.1, 1.0, 0.1)
        threshold_analysis = {}
        
        for threshold in thresholds:
            pred_at_threshold = (y_prob >= threshold).astype(int)
            fp_at_threshold = ((y_true == 0) & (pred_at_threshold == 1)).sum()
            fn_at_threshold = ((y_true == 1) & (pred_at_threshold == 0)).sum()
            
            threshold_analysis[f'threshold_{threshold:.1f}'] = {
                'false_positives': fp_at_threshold,
                'false_negatives': fn_at_threshold,
                'total_errors': fp_at_threshold + fn_at_threshold
            }
        
        analysis['threshold_analysis'] = threshold_analysis
        return analysis
    
    def _analyze_error_features(self, X_test: pd.DataFrame, y_true: np.array, 
                               y_pred: np.array, misclassified_indices: np.array,
                               fp_indices: np.array, fn_indices: np.array,
                               feature_names: List[str]) -> Dict[str, Any]:
        """Analyze feature patterns in misclassifications."""
        
        if isinstance(X_test, np.ndarray):
            X_test_df = pd.DataFrame(X_test, columns=feature_names)
        else:
            X_test_df = X_test.copy()
        
        analysis = {}
        
        # Boolean masks for correct and incorrect predictions
        correct_mask = (y_true == y_pred)
        misclassified_mask = (y_true != y_pred)
        
        feature_stats = {}
        for i, feature in enumerate(feature_names):
            if i < X_test_df.shape[1]:
                correct_values = X_test_df.iloc[correct_mask, i]
                incorrect_values = X_test_df.iloc[misclassified_mask, i]
                
                if len(correct_values) == 0 or len(incorrect_values) == 0:
                    continue
                
                correct_mean = np.mean(correct_values)
                incorrect_mean = np.mean(incorrect_values)
                correct_std = np.std(correct_values) or 1e-8
                
                feature_stats[feature] = {
                    'correct_mean': correct_mean,
                    'correct_std': correct_std,
                    'incorrect_mean': incorrect_mean,
                    'incorrect_std': np.std(incorrect_values),
                    'difference': incorrect_mean - correct_mean,
                    'effect_size': abs(incorrect_mean - correct_mean) / correct_std
                }
        
        analysis['feature_statistics'] = feature_stats
        
        # Most influential features in errors
        feature_importance = sorted(
            [(feature, stats['effect_size']) for feature, stats in feature_stats.items()],
            key=lambda x: x[1], reverse=True
        )
        
        analysis['top_error_features'] = feature_importance[:10]
        
        # Specific analysis for false positives and false negatives
        if len(fp_indices) > 0:
            fp_feature_stats = {}
            for i, feature in enumerate(feature_names):
                if i < X_test_df.shape[1]:
                    fp_values = X_test_df.iloc[fp_indices, i]
                    tn_values = X_test_df.iloc[(y_true == 0) & (y_pred == 0), i]
                    
                    if len(tn_values) > 0:
                        fp_feature_stats[feature] = {
                            'fp_mean': np.mean(fp_values),
                            'tn_mean': np.mean(tn_values),
                            'difference': np.mean(fp_values) - np.mean(tn_values)
                        }
            
            analysis['false_positive_features'] = fp_feature_stats
        
        if len(fn_indices) > 0:
            fn_feature_stats = {}
            for i, feature in enumerate(feature_names):
                if i < X_test_df.shape[1]:
                    fn_values = X_test_df.iloc[fn_indices, i]
                    tp_values = X_test_df.iloc[(y_true == 1) & (y_pred == 1), i]
                    
                    if len(tp_values) > 0:
                        fn_feature_stats[feature] = {
                            'fn_mean': np.mean(fn_values),
                            'tp_mean': np.mean(tp_values),
                            'difference': np.mean(fn_values) - np.mean(tp_values)
                        }
            
            analysis['false_negative_features'] = fn_feature_stats
        
        return analysis
    
    def _analyze_error_severity(self, y_true: np.array, y_pred: np.array,
                              y_prob: np.array, fp_indices: np.array,
                              fn_indices: np.array) -> Dict[str, Any]:
        """Analyze the severity of different types of errors."""
        
        severity_analysis = {}
        
        # False Negative Severity (more critical in disease risk prediction)
        if len(fn_indices) > 0:
            fn_probs = y_prob[fn_indices]
            fn_severity_levels = []
            
            for prob in fn_probs:
                if prob >= 0.8:
                    fn_severity_levels.append('Critical')  # High confidence wrong prediction
                elif prob >= 0.6:
                    fn_severity_levels.append('High')
                elif prob >= 0.4:
                    fn_severity_levels.append('Medium')
                else:
                    fn_severity_levels.append('Low')
            
            severity_counts = pd.Series(fn_severity_levels).value_counts()
            severity_analysis['false_negative_severity'] = {
                'distribution': severity_counts.to_dict(),
                'most_common': severity_counts.index[0],
                'critical_count': severity_counts.get('Critical', 0),
                'high_confidence_errors': len(fn_probs[fn_probs >= 0.6])
            }
        
        # False Positive Severity (less critical but still important)
        if len(fp_indices) > 0:
            fp_probs = y_prob[fp_indices]
            fp_severity_levels = []
            
            for prob in fp_probs:
                if prob >= 0.9:
                    fp_severity_levels.append('High')  # Very confident wrong positive
                elif prob >= 0.7:
                    fp_severity_levels.append('Medium')
                else:
                    fp_severity_levels.append('Low')
            
            severity_counts = pd.Series(fp_severity_levels).value_counts()
            severity_analysis['false_positive_severity'] = {
                'distribution': severity_counts.to_dict(),
                'most_common': severity_counts.index[0],
                'high_confidence_errors': len(fp_probs[fp_probs >= 0.7])
            }
        
        # Overall error severity score
        total_errors = len(fp_indices) + len(fn_indices)
        critical_errors = severity_analysis.get('false_negative_severity', {}).get('critical_count', 0)
        high_confidence_errors = severity_analysis.get('false_negative_severity', {}).get('high_confidence_errors', 0) + \
                               severity_analysis.get('false_positive_severity', {}).get('high_confidence_errors', 0)
        
        severity_analysis['overall_severity'] = {
            'total_errors': total_errors,
            'critical_errors': critical_errors,
            'high_confidence_errors': high_confidence_errors,
            'severity_score': (critical_errors * 3 + high_confidence_errors * 2) / max(total_errors, 1)
        }
        
        return severity_analysis
    
    def _analyze_prediction_confidence(self, y_true: np.array, y_pred: np.array,
                                       y_prob: np.array, 
                                       misclassified_indices: np.array,
                                       fp_indices: np.array, 
                                       fn_indices: np.array) -> Dict[str, Any]:
        """Analyze prediction confidence patterns."""
        
        # Boolean masks
        misclassified_mask = (y_true != y_pred)
        correct_mask = (y_true == y_pred)
        
        # Overall confidence analysis (0-1 scale around 0.5)
        all_confidences = np.abs(y_prob - 0.5) * 2
        correct_confidences = np.abs(y_prob[correct_mask] - 0.5) * 2
        error_confidences = np.abs(y_prob[misclassified_mask] - 0.5) * 2
        
        confidence_analysis = {
            'overall': {
                'mean_confidence': float(np.mean(all_confidences)) if len(all_confidences) else 0.0,
                'std_confidence': float(np.std(all_confidences)) if len(all_confidences) else 0.0
            },
            'correct_predictions': {
                'mean_confidence': float(np.mean(correct_confidences)) if len(correct_confidences) else 0.0,
                'std_confidence': float(np.std(correct_confidences)) if len(correct_confidences) else 0.0
            },
            'misclassifications': {
                'mean_confidence': float(np.mean(error_confidences)) if len(error_confidences) else 0.0,
                'std_confidence': float(np.std(error_confidences)) if len(error_confidences) else 0.0
            }
        }
        
        # Confidence threshold analysis
        confidence_thresholds = np.arange(0.5, 1.0, 0.1)
        threshold_analysis = {}
        
        for threshold in confidence_thresholds:
            high_confidence_mask = all_confidences >= threshold
            high_confidence_total = int(np.sum(high_confidence_mask))
            if high_confidence_total > 0:
                high_confidence_errors = int(np.sum(misclassified_mask & high_confidence_mask))
                threshold_analysis[f'confidence_{threshold:.1f}'] = {
                    'total_samples': high_confidence_total,
                    'error_rate': high_confidence_errors / high_confidence_total,
                    'error_count': high_confidence_errors
                }
        
        confidence_analysis['threshold_analysis'] = threshold_analysis
        
        # Low confidence predictions analysis
        low_confidence_threshold = 0.6
        low_confidence_mask = all_confidences < low_confidence_threshold
        low_confidence_total = int(np.sum(low_confidence_mask))
        if low_confidence_total > 0:
            low_confidence_errors = int(np.sum(misclassified_mask & low_confidence_mask))
            confidence_analysis['low_confidence'] = {
                'total_samples': low_confidence_total,
                'error_rate': low_confidence_errors / low_confidence_total,
                'error_count': low_confidence_errors
            }
        
        return confidence_analysis
    
    def analyze_learning_curves(self, model, X: pd.DataFrame, y: np.array,
                              cv: int = 5, train_sizes: np.array = None) -> Dict[str, Any]:
        """
        Analyze learning curves to identify bias-variance tradeoff.
        
        Args:
            model: Machine learning model
            X: Features
            y: Target
            cv: Cross-validation folds
            train_sizes: Training sizes to evaluate
            
        Returns:
            Learning curve analysis results
        """
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)
        
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X, y, cv=cv, train_sizes=train_sizes, 
            scoring='recall', random_state=42
        )
        
        analysis = {
            'train_sizes': train_sizes_abs,
            'train_scores_mean': np.mean(train_scores, axis=1),
            'train_scores_std': np.std(train_scores, axis=1),
            'val_scores_mean': np.mean(val_scores, axis=1),
            'val_scores_std': np.std(val_scores, axis=1)
        }
        
        # Bias-variance analysis
        final_train_score = np.mean(train_scores[-1])
        final_val_score = np.mean(val_scores[-1])
        
        if final_train_score > 0.9 and final_val_score < final_train_score - 0.1:
            bias_variance_assessment = "High Variance (Overfitting)"
        elif final_train_score < 0.7 and final_val_score < 0.7:
            bias_variance_assessment = "High Bias (Underfitting)"
        elif final_train_score < 0.9 and final_val_score < final_train_score - 0.05:
            bias_variance_assessment = "Both High Bias and High Variance"
        else:
            bias_variance_assessment = "Good Bias-Variance Tradeoff"
        
        analysis['bias_variance_assessment'] = bias_variance_assessment
        analysis['final_gap'] = final_train_score - final_val_score
        
        self.error_analysis_results['learning_curves'] = analysis
        return analysis
    
    def analyze_threshold_optimization(self, y_true: np.array, y_prob: np.array,
                                     metric: str = 'f1') -> Dict[str, Any]:
        """
        Analyze optimal threshold for classification.
        
        Args:
            y_true: True labels
            y_prob: Prediction probabilities
            metric: Metric to optimize ('f1', 'recall', 'precision', 'accuracy')
            
        Returns:
            Threshold optimization analysis
        """
        from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score
        
        thresholds = np.arange(0.1, 1.0, 0.01)
        metric_scores = []
        
        metric_func = {
            'f1': f1_score,
            'recall': recall_score,
            'precision': precision_score,
            'accuracy': accuracy_score
        }[metric]
        
        for threshold in thresholds:
            y_pred_threshold = (y_prob >= threshold).astype(int)
            score = metric_func(y_true, y_pred_threshold)
            metric_scores.append(score)
        
        optimal_threshold = thresholds[np.argmax(metric_scores)]
        optimal_score = max(metric_scores)
        
        # Calculate metrics at optimal threshold
        y_pred_optimal = (y_prob >= optimal_threshold).astype(int)
        
        analysis = {
            'optimal_threshold': optimal_threshold,
            'optimal_score': optimal_score,
            'metric_optimized': metric,
            'thresholds': thresholds.tolist(),
            'scores': metric_scores,
            'metrics_at_optimal': {
                'accuracy': accuracy_score(y_true, y_pred_optimal),
                'precision': precision_score(y_true, y_pred_optimal),
                'recall': recall_score(y_true, y_pred_optimal),
                'f1': f1_score(y_true, y_pred_optimal)
            }
        }
        
        self.error_analysis_results['threshold_optimization'] = analysis
        return analysis
    
    def generate_error_report(self, model_name: str = "Model") -> str:
        """
        Generate comprehensive error analysis report.
        
        Args:
            model_name: Name of the model being analyzed
            
        Returns:
            Formatted error analysis report
        """
        report = []
        report.append(f"ADVANCED ERROR ANALYSIS REPORT - {model_name.upper()}")
        report.append("=" * 60)
        
        if 'misclassifications' in self.error_analysis_results:
            misclass = self.error_analysis_results['misclassifications']
            
            # Misclassification summary
            summary = misclass['misclassification_summary']
            report.append("\nMISCLASSIFICATION SUMMARY:")
            report.append("-" * 30)
            report.append(f"Total Samples: {summary['total_samples']}")
            report.append(f"Misclassified: {summary['misclassified_count']} ({summary['misclassification_rate']:.2%})")
            report.append(f"False Positives: {summary['false_positives']} ({summary['fp_rate']:.2%})")
            report.append(f"False Negatives: {summary['fn_rate']:.2%})")
            
            # Severity analysis
            if 'severity_analysis' in misclass:
                severity = misclass['severity_analysis']
                report.append("\nERROR SEVERITY ANALYSIS:")
                report.append("-" * 25)
                if 'overall_severity' in severity:
                    overall = severity['overall_severity']
                    report.append(f"Severity Score: {overall['severity_score']:.3f}")
                    report.append(f"Critical Errors: {overall['critical_errors']}")
                    report.append(f"High Confidence Errors: {overall['high_confidence_errors']}")
            
            # Confidence analysis
            if 'confidence_analysis' in misclass:
                confidence = misclass['confidence_analysis']
                report.append("\nCONFIDENCE ANALYSIS:")
                report.append("-" * 20)
                correct_conf = confidence['correct_predictions']['mean_confidence']
                error_conf = confidence['misclassifications']['mean_confidence']
                report.append(f"Correct Predictions Avg Confidence: {correct_conf:.3f}")
                report.append(f"Misclassifications Avg Confidence: {error_conf:.3f}")
                report.append(f"Confidence Gap: {correct_conf - error_conf:.3f}")
        
        # Learning curves
        if 'learning_curves' in self.error_analysis_results:
            lc = self.error_analysis_results['learning_curves']
            report.append("\nLEARNING CURVE ANALYSIS:")
            report.append("-" * 25)
            report.append(f"Assessment: {lc['bias_variance_assessment']}")
            report.append(f"Final Gap: {lc['final_gap']:.3f}")
        
        # Threshold optimization
        if 'threshold_optimization' in self.error_analysis_results:
            to = self.error_analysis_results['threshold_optimization']
            report.append("\nTHRESHOLD OPTIMIZATION:")
            report.append("-" * 25)
            report.append(f"Optimal Threshold: {to['optimal_threshold']:.3f}")
            report.append(f"Optimal {to['metric_optimized'].upper()}: {to['optimal_score']:.3f}")
        
        return "\n".join(report)
    
    def create_error_visualizations(self, save_path: str = None) -> Dict[str, Any]:
        """
        Create comprehensive visualizations for error analysis.
        
        Args:
            save_path: Path to save visualizations
            
        Returns:
            Dictionary with visualization figures
        """
        figures = {}
        
        if 'misclassifications' in self.error_analysis_results:
            misclass = self.error_analysis_results['misclassifications']
            
            # Probability distribution plot
            if 'probability_analysis' in misclass:
                prob_analysis = misclass['probability_analysis']
                
                fig, axes = plt.subplots(2, 2, figsize=(15, 12))
                
                # Correct predictions
                correct_probs = np.random.normal(
                    prob_analysis['correct_predictions']['mean_probability'],
                    prob_analysis['correct_predictions']['std_probability'],
                    100
                )
                axes[0, 0].hist(correct_probs, bins=20, alpha=0.7, label='Correct', color='green')
                axes[0, 0].set_title('Correct Predictions - Probability Distribution')
                axes[0, 0].set_xlabel('Probability')
                axes[0, 0].set_ylabel('Frequency')
                axes[0, 0].legend()
                
                # False positives
                if 'false_positives' in prob_analysis:
                    fp_probs = np.random.normal(
                        prob_analysis['false_positives']['mean_probability'],
                        prob_analysis['false_positives']['std_probability'],
                        50
                    )
                    axes[0, 1].hist(fp_probs, bins=20, alpha=0.7, label='False Positives', color='red')
                    axes[0, 1].set_title('False Positives - Probability Distribution')
                    axes[0, 1].set_xlabel('Probability')
                    axes[0, 1].set_ylabel('Frequency')
                    axes[0, 1].legend()
                
                # False negatives
                if 'false_negatives' in prob_analysis:
                    fn_probs = np.random.normal(
                        prob_analysis['false_negatives']['mean_probability'],
                        prob_analysis['false_negatives']['std_probability'],
                        50
                    )
                    axes[1, 0].hist(fn_probs, bins=20, alpha=0.7, label='False Negatives', color='orange')
                    axes[1, 0].set_title('False Negatives - Probability Distribution')
                    axes[1, 0].set_xlabel('Probability')
                    axes[1, 0].set_ylabel('Frequency')
                    axes[1, 0].legend()
                
                # Threshold analysis
                if 'threshold_analysis' in prob_analysis:
                    thresholds = list(prob_analysis['threshold_analysis'].keys())
                    fp_errors = [prob_analysis['threshold_analysis'][t]['false_positives'] for t in thresholds]
                    fn_errors = [prob_analysis['threshold_analysis'][t]['false_negatives'] for t in thresholds]
                    
                    threshold_values = [float(t.split('_')[1]) for t in thresholds]
                    
                    axes[1, 1].plot(threshold_values, fp_errors, label='False Positives', color='red')
                    axes[1, 1].plot(threshold_values, fn_errors, label='False Negatives', color='orange')
                    axes[1, 1].set_xlabel('Threshold')
                    axes[1, 1].set_ylabel('Error Count')
                    axes[1, 1].set_title('Errors vs Threshold')
                    axes[1, 1].legend()
                    axes[1, 1].grid(True)
                
                plt.tight_layout()
                figures['probability_analysis'] = fig
        
        # Learning curves
        if 'learning_curves' in self.error_analysis_results:
            lc = self.error_analysis_results['learning_curves']
            
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            
            train_mean = lc['train_scores_mean']
            train_std = lc['train_scores_std']
            val_mean = lc['val_scores_mean']
            val_std = lc['val_scores_std']
            
            ax.plot(lc['train_sizes'], train_mean, 'o-', color='blue', label='Training Score')
            ax.fill_between(lc['train_sizes'], train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
            
            ax.plot(lc['train_sizes'], val_mean, 'o-', color='red', label='Validation Score')
            ax.fill_between(lc['train_sizes'], val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
            
            ax.set_xlabel('Training Set Size')
            ax.set_ylabel('Score')
            ax.set_title(f'Learning Curves - {lc["bias_variance_assessment"]}')
            ax.legend()
            ax.grid(True)
            
            figures['learning_curves'] = fig
        
        # Threshold optimization
        if 'threshold_optimization' in self.error_analysis_results:
            to = self.error_analysis_results['threshold_optimization']
            
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            
            ax.plot(to['thresholds'], to['scores'], 'b-', linewidth=2)
            ax.axvline(to['optimal_threshold'], color='red', linestyle='--', 
                       label=f'Optimal Threshold: {to["optimal_threshold"]:.3f}')
            ax.axhline(to['optimal_score'], color='green', linestyle='--', alpha=0.5)
            
            ax.set_xlabel('Threshold')
            ax.set_ylabel(f'{to["metric_optimized"].upper()} Score')
            ax.set_title(f'Threshold Optimization - {to["metric_optimized"].upper()}')
            ax.legend()
            ax.grid(True)
            
            figures['threshold_optimization'] = fig
        
        # Save figures if path provided
        if save_path:
            for name, fig in figures.items():
                fig.savefig(f"{save_path}/{name}.png", dpi=300, bbox_inches='tight')
        
        return figures


def perform_comprehensive_error_analysis(model, X_test: pd.DataFrame, y_true: np.array,
                                       y_pred: np.array, y_prob: np.array,
                                       feature_names: List[str] = None,
                                       model_name: str = "Model") -> Dict[str, Any]:
    """
    Convenience function for comprehensive error analysis.
    
    Args:
        model: Trained model
        X_test: Test features
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities
        feature_names: Names of features
        model_name: Name of the model
        
    Returns:
        Comprehensive error analysis results
    """
    analyzer = AdvancedErrorAnalyzer()
    
    # Perform all analyses
    results = {}
    results['misclassifications'] = analyzer.analyze_misclassifications(
        y_true, y_pred, y_prob, X_test, feature_names
    )
    
    results['threshold_optimization'] = analyzer.analyze_threshold_optimization(y_true, y_prob)
    
    # Generate report
    report = analyzer.generate_error_report(model_name)
    results['report'] = report
    
    # Create visualizations
    figures = analyzer.create_error_visualizations()
    results['visualizations'] = figures
    
    return results
