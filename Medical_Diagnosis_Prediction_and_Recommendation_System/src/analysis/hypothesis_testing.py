"""
Statistical Hypothesis Testing Module for Medical Data Analysis
Provides comprehensive statistical tests for medical datasets
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, ttest_ind, kruskal
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.weightstats import ttest_ind
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')


class MedicalHypothesisTesting:
    """
    Comprehensive statistical hypothesis testing for medical datasets.
    """
    
    def __init__(self):
        self.test_results = {}
        self.significance_level = 0.05
    
    def test_normality(self, data: pd.Series, feature_name: str) -> Dict[str, Any]:
        """
        Test for normality using Shapiro-Wilk and Kolmogorov-Smirnov tests.
        
        Args:
            data: Feature data to test
            feature_name: Name of the feature
            
        Returns:
            Dictionary with test results
        """
        results = {}
        
        # Shapiro-Wilk test (for n < 5000)
        if len(data) < 5000:
            shapiro_stat, shapiro_p = stats.shapiro(data)
            results['shapiro_wilk'] = {
                'statistic': shapiro_stat,
                'p_value': shapiro_p,
                'is_normal': shapiro_p > self.significance_level,
                'interpretation': 'Normal distribution' if shapiro_p > self.significance_level else 'Not normal'
            }
        
        # Kolmogorov-Smirnov test
        ks_stat, ks_p = stats.kstest(data, 'norm', args=(np.mean(data), np.std(data)))
        results['kolmogorov_smirnov'] = {
            'statistic': ks_stat,
            'p_value': ks_p,
            'is_normal': ks_p > self.significance_level,
            'interpretation': 'Normal distribution' if ks_p > self.significance_level else 'Not normal'
        }
        
        # D'Agostino's normality test
        if len(data) >= 20:
            dagostino_stat, dagostino_p = stats.normaltest(data)
            results['dagostino'] = {
                'statistic': dagostino_stat,
                'p_value': dagostino_p,
                'is_normal': dagostino_p > self.significance_level,
                'interpretation': 'Normal distribution' if dagostino_p > self.significance_level else 'Not normal'
            }
        
        self.test_results[f'{feature_name}_normality'] = results
        return results
    
    def test_categorical_association(self, data1: pd.Series, data2: pd.Series, 
                                   test_name: str) -> Dict[str, Any]:
        """
        Test association between two categorical variables.
        
        Args:
            data1, data2: Categorical variables
            test_name: Name for the test
            
        Returns:
            Dictionary with test results
        """
        # Create contingency table
        contingency_table = pd.crosstab(data1, data2)
        
        results = {}
        
        # Chi-square test of independence
        if contingency_table.size > 0 and min(contingency_table.shape) > 1:
            try:
                chi2_stat, chi2_p, dof, expected = chi2_contingency(contingency_table)
                results['chi_square'] = {
                    'statistic': chi2_stat,
                    'p_value': chi2_p,
                    'degrees_of_freedom': dof,
                    'is_significant': chi2_p < self.significance_level,
                    'interpretation': 'Significant association' if chi2_p < self.significance_level else 'No significant association',
                    'contingency_table': contingency_table.to_dict()
                }
            except ValueError:
                results['chi_square'] = {'error': 'Chi-square test failed'}
        
        # Fisher's exact test (for 2x2 tables)
        if contingency_table.shape == (2, 2):
            try:
                odds_ratio, fisher_p = fisher_exact(contingency_table)
                results['fisher_exact'] = {
                    'odds_ratio': odds_ratio,
                    'p_value': fisher_p,
                    'is_significant': fisher_p < self.significance_level,
                    'interpretation': 'Significant association' if fisher_p < self.significance_level else 'No significant association'
                }
            except ValueError:
                results['fisher_exact'] = {'error': 'Fisher exact test failed'}
        
        self.test_results[test_name] = results
        return results
    
    def test_group_differences(self, group1: pd.Series, group2: pd.Series, 
                            test_name: str, parametric: bool = None) -> Dict[str, Any]:
        """
        Test differences between two groups.
        
        Args:
            group1, group2: Data for two groups
            test_name: Name for the test
            parametric: Force parametric/non-parametric test (auto-detected if None)
            
        Returns:
            Dictionary with test results
        """
        results = {}
        
        # Auto-detect if parametric test should be used
        if parametric is None:
            # Test normality for both groups
            _, p1 = stats.shapiro(group1) if len(group1) < 5000 else (0, 0)
            _, p2 = stats.shapiro(group2) if len(group2) < 5000 else (0, 0)
            parametric = (p1 > self.significance_level) and (p2 > self.significance_level)
        
        if parametric:
            # Parametric tests
            # Levene's test for equality of variances
            levene_stat, levene_p = stats.levene(group1, group2)
            
            # Choose appropriate t-test based on variance equality
            if levene_p > self.significance_level:
                # Equal variances - Student's t-test
                t_stat, t_p = ttest_ind(group1, group2, equal_var=True)
                test_used = "Student's t-test (equal variances)"
            else:
                # Unequal variances - Welch's t-test
                t_stat, t_p = ttest_ind(group1, group2, equal_var=False)
                test_used = "Welch's t-test (unequal variances)"
            
            results['parametric'] = {
                'test_used': test_used,
                'statistic': t_stat,
                'p_value': t_p,
                'levene_p_value': levene_p,
                'is_significant': t_p < self.significance_level,
                'interpretation': 'Significant difference' if t_p < self.significance_level else 'No significant difference',
                'group1_mean': np.mean(group1),
                'group2_mean': np.mean(group2),
                'group1_std': np.std(group1),
                'group2_std': np.std(group2)
            }
        
        else:
            # Non-parametric tests
            # Mann-Whitney U test
            u_stat, u_p = mannwhitneyu(group1, group2, alternative='two-sided')
            
            results['non_parametric'] = {
                'test_used': "Mann-Whitney U test",
                'statistic': u_stat,
                'p_value': u_p,
                'is_significant': u_p < self.significance_level,
                'interpretation': 'Significant difference' if u_p < self.significance_level else 'No significant difference',
                'group1_median': np.median(group1),
                'group2_median': np.median(group2),
                'group1_iqr': np.percentile(group1, 75) - np.percentile(group1, 25),
                'group2_iqr': np.percentile(group2, 75) - np.percentile(group2, 25)
            }
        
        self.test_results[test_name] = results
        return results
    
    def test_correlation_significance(self, data1: pd.Series, data2: pd.Series, 
                                    test_name: str, method: str = 'pearson') -> Dict[str, Any]:
        """
        Test significance of correlation between two variables.
        
        Args:
            data1, data2: Variables to correlate
            test_name: Name for the test
            method: 'pearson', 'spearman', or 'kendall'
            
        Returns:
            Dictionary with test results
        """
        results = {}
        
        if method == 'pearson':
            corr_stat, corr_p = stats.pearsonr(data1, data2)
        elif method == 'spearman':
            corr_stat, corr_p = stats.spearmanr(data1, data2)
        elif method == 'kendall':
            corr_stat, corr_p = stats.kendalltau(data1, data2)
        else:
            raise ValueError("Method must be 'pearson', 'spearman', or 'kendall'")
        
        results['correlation'] = {
            'method': method,
            'correlation_coefficient': corr_stat,
            'p_value': corr_p,
            'is_significant': corr_p < self.significance_level,
            'interpretation': 'Significant correlation' if corr_p < self.significance_level else 'No significant correlation',
            'strength': self._interpret_correlation_strength(abs(corr_stat))
        }
        
        self.test_results[test_name] = results
        return results
    
    def _interpret_correlation_strength(self, corr_coeff: float) -> str:
        """Interpret correlation coefficient strength."""
        abs_corr = abs(corr_coeff)
        if abs_corr < 0.1:
            return 'Negligible'
        elif abs_corr < 0.3:
            return 'Weak'
        elif abs_corr < 0.5:
            return 'Moderate'
        elif abs_corr < 0.7:
            return 'Strong'
        else:
            return 'Very Strong'
    
    def test_proportion_differences(self, successes1: int, n1: int, 
                                  successes2: int, n2: int, 
                                  test_name: str) -> Dict[str, Any]:
        """
        Test differences between two proportions.
        
        Args:
            successes1, successes2: Number of successes in each group
            n1, n2: Total number in each group
            test_name: Name for the test
            
        Returns:
            Dictionary with test results
        """
        count = np.array([successes1, successes2])
        nobs = np.array([n1, n2])
        
        # Two-proportion z-test
        z_stat, z_p = proportions_ztest(count, nobs)
        
        # Calculate proportions
        prop1 = successes1 / n1
        prop2 = successes2 / n2
        
        results = {
            'test_used': 'Two-proportion z-test',
            'statistic': z_stat,
            'p_value': z_p,
            'is_significant': z_p < self.significance_level,
            'interpretation': 'Significant difference' if z_p < self.significance_level else 'No significant difference',
            'proportion1': prop1,
            'proportion2': prop2,
            'difference': prop1 - prop2,
            'confidence_interval': self._calculate_proportion_ci(successes1, n1, successes2, n2)
        }
        
        self.test_results[test_name] = results
        return results
    
    def _calculate_proportion_ci(self, successes1: int, n1: int, 
                                successes2: int, n2: int, 
                                confidence: float = 0.95) -> Tuple[float, float]:
        """Calculate confidence interval for difference in proportions."""
        from statsmodels.stats.proportion import proportion_confint
        
        # Get confidence intervals for each proportion
        ci1 = proportion_confint(successes1, n1, alpha=1-confidence, method='wilson')
        ci2 = proportion_confint(successes2, n2, alpha=1-confidence, method='wilson')
        
        # Difference in proportions
        diff = (successes1/n1) - (successes2/n2)
        
        # Approximate confidence interval for difference
        se_diff = np.sqrt((ci1[1]-ci1[0])**2/4 + (ci2[1]-ci2[0])**2/4)
        margin = stats.norm.ppf(1-(1-confidence)/2) * se_diff
        
        return (diff - margin, diff + margin)
    
    def comprehensive_medical_analysis(self, df: pd.DataFrame, 
                                   target_col: str, 
                                   dataset_type: str = 'heart') -> Dict[str, Any]:
        """
        Perform comprehensive hypothesis testing for medical dataset.
        
        Args:
            df: Medical dataset
            target_col: Target variable column name
            dataset_type: Type of dataset ('heart', 'lung', 'kidney')
            
        Returns:
            Dictionary with all test results
        """
        analysis_results = {}
        
        # Separate features by type
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # Remove target from feature lists
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        if target_col in categorical_cols:
            categorical_cols.remove(target_col)
        
        # Test normality for numeric features
        analysis_results['normality_tests'] = {}
        for col in numeric_cols:
            analysis_results['normality_tests'][col] = self.test_normality(df[col], col)
        
        # Test associations with target for categorical features
        if target_col in categorical_cols:
            analysis_results['categorical_associations'] = {}
            for col in categorical_cols:
                analysis_results['categorical_associations'][col] = \
                    self.test_categorical_association(df[col], df[target_col], f"{col}_vs_{target_col}")
        
        # Test group differences for numeric features
        if target_col in categorical_cols:
            # Get unique values of target
            target_values = df[target_col].unique()
            if len(target_values) == 2:
                group1 = df[df[target_col] == target_values[0]]
                group2 = df[df[target_col] == target_values[1]]
                
                analysis_results['group_differences'] = {}
                for col in numeric_cols:
                    analysis_results['group_differences'][col] = \
                        self.test_group_differences(group1[col], group2[col], f"{col}_by_{target_col}")
        
        # Test correlations between numeric features
        analysis_results['correlation_tests'] = {}
        if len(numeric_cols) >= 2:
            for i, col1 in enumerate(numeric_cols):
                for col2 in numeric_cols[i+1:]:
                    analysis_results['correlation_tests'][f"{col1}_vs_{col2}"] = \
                        self.test_correlation_significance(df[col1], df[col2], f"{col1}_vs_{col2}")
        
        # Test proportion differences for categorical features
        if target_col in categorical_cols and len(categorical_cols) > 0:
            analysis_results['proportion_differences'] = {}
            target_values = df[target_col].unique()
            if len(target_values) == 2:
                for col in categorical_cols:
                    # Create contingency table
                    contingency = pd.crosstab(df[col], df[target_col])
                    if contingency.shape == (2, 2):
                        # Extract values for 2x2 table
                        successes1 = contingency.iloc[0, 1] if 1 in contingency.columns else 0
                        n1 = contingency.iloc[0, 0] + successes1
                        successes2 = contingency.iloc[1, 1] if 1 in contingency.columns else 0
                        n2 = contingency.iloc[1, 0] + successes2
                        
                        if n1 > 0 and n2 > 0:
                            analysis_results['proportion_differences'][col] = \
                                self.test_proportion_differences(successes1, n1, successes2, n2, f"{col}_proportions")
        
        self.test_results[f'{dataset_type}_comprehensive'] = analysis_results
        return analysis_results
    
    def generate_summary_report(self, test_results: Dict = None) -> str:
        """
        Generate a summary report of all hypothesis tests.
        
        Args:
            test_results: Test results dictionary (uses self.test_results if None)
            
        Returns:
            Formatted summary report string
        """
        if test_results is None:
            test_results = self.test_results
        
        report = []
        report.append("STATISTICAL HYPOTHESIS TESTING SUMMARY REPORT")
        report.append("=" * 60)
        report.append(f"Significance Level: {self.significance_level}")
        report.append("")
        
        significant_tests = 0
        total_tests = 0
        
        for test_name, results in test_results.items():
            if isinstance(results, dict) and 'comprehensive' not in test_name:
                report.append(f"\n{test_name.upper()}:")
                report.append("-" * 40)
                
                for sub_test, sub_results in results.items():
                    if isinstance(sub_results, dict) and 'p_value' in sub_results:
                        total_tests += 1
                        p_val = sub_results['p_value']
                        is_sig = sub_results.get('is_significant', False)
                        interpretation = sub_results.get('interpretation', 'N/A')
                        
                        if is_sig:
                            significant_tests += 1
                        
                        report.append(f"  {sub_test}: p = {p_val:.4f} - {interpretation}")
        
        # Summary statistics
        report.append("\n" + "=" * 60)
        report.append("SUMMARY STATISTICS:")
        report.append(f"Total Tests: {total_tests}")
        report.append(f"Significant Results: {significant_tests}")
        report.append(f"Significance Rate: {significant_tests/total_tests*100:.1f}%")
        
        return "\n".join(report)


def perform_medical_hypothesis_analysis(df: pd.DataFrame, 
                                       target_col: str, 
                                       dataset_type: str = 'heart') -> Dict[str, Any]:
    """
    Convenience function to perform comprehensive hypothesis testing on medical data.
    
    Args:
        df: Medical dataset
        target_col: Target variable column name
        dataset_type: Type of dataset
        
    Returns:
        Dictionary with all test results
    """
    tester = MedicalHypothesisTesting()
    return tester.comprehensive_medical_analysis(df, target_col, dataset_type)
