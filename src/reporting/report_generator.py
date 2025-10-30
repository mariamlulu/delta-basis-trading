"""
LaTeX report generator for trading strategy analysis.

This module generates comprehensive PDF reports using LaTeX templates
with performance analysis, visualizations, and detailed results.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import logging
import subprocess
import shutil
import os

from backtest.backtest_engine import BacktestResults
from reporting.performance_analyzer import PerformanceMetrics


class ReportGenerator:
    """
    LaTeX report generator for comprehensive strategy analysis.
    
    This class generates professional PDF reports with performance
    analysis, visualizations, and detailed trading statistics.
    """
    
    def __init__(self, output_dir: str = ".", template_dir: Optional[str] = None):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory to save generated reports
            template_dir: Directory containing LaTeX templates (optional)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.template_dir = Path(template_dir) if template_dir else None
        
        self.logger = logging.getLogger(__name__)
        
        # Check if LaTeX is available
        self.latex_available = self._check_latex_availability()
    
    def generate_comprehensive_report(self, results: BacktestResults, metrics: PerformanceMetrics,
                                    visualizations: Dict[str, str],
                                    report_title: str = "Delta Basis Trading Strategy Analysis",
                                    timestamp: Optional[str] = None) -> Optional[str]:
        """
        Generate comprehensive PDF report.
        
        Args:
            results: BacktestResults object
            metrics: PerformanceMetrics object
            visualizations: Dictionary with visualization names and file paths
            report_title: Title for the report
            timestamp: Optional timestamp for filename
            
        Returns:
            Path to generated PDF or None if failed
        """
        if not self.latex_available:
            self.logger.error("LaTeX not available, cannot generate PDF report")
            return None
        
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        try:
            # Generate LaTeX content
            latex_content = self._generate_latex_content(
                results, metrics, visualizations, report_title
            )
            
            # Write LaTeX file
            tex_filename = f"strategy_report_{timestamp}.tex"
            tex_filepath = self.output_dir / tex_filename
            
            with open(tex_filepath, 'w', encoding='utf-8') as f:
                f.write(latex_content)
            
            # Compile to PDF
            pdf_filepath = self._compile_latex_to_pdf(tex_filepath)
            
            if pdf_filepath:
                self.logger.info(f"Generated comprehensive report: {pdf_filepath}")
                return str(pdf_filepath)
            else:
                self.logger.error("Failed to compile LaTeX to PDF")
                return None
                
        except Exception as e:
            self.logger.error(f"Error generating comprehensive report: {e}")
            return None
    
    def _generate_latex_content(self, results: BacktestResults, metrics: PerformanceMetrics,
                              visualizations: Dict[str, str], report_title: str) -> str:
        """
        Generate complete LaTeX document content.
        
        Args:
            results: BacktestResults object
            metrics: PerformanceMetrics object
            visualizations: Dictionary with visualization paths
            report_title: Report title
            
        Returns:
            Complete LaTeX document as string
        """
        # Document header
        latex_content = self._generate_document_header(report_title)
        
        # Title page
        latex_content += self._generate_title_page(report_title, results)
        
        # Executive summary
        latex_content += self._generate_executive_summary(metrics)
        
        # Strategy overview
        latex_content += self._generate_strategy_overview(results)
        
        # Performance analysis
        latex_content += self._generate_performance_analysis(metrics, visualizations)
        
        # Risk analysis
        latex_content += self._generate_risk_analysis(metrics, visualizations)
        
        # Trading analysis
        latex_content += self._generate_trading_analysis(results, metrics)
        
        # Detailed results
        latex_content += self._generate_detailed_results(results)
        
        # Appendices
        latex_content += self._generate_appendices(results, metrics)
        
        # Document footer
        latex_content += self._generate_document_footer()
        
        return latex_content
    
    def _generate_document_header(self, title: str) -> str:
        """Generate LaTeX document header and preamble."""
        return f"""\\documentclass[11pt,a4paper]{{article}}

% Packages
\\usepackage[utf8]{{inputenc}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{geometry}}
\\usepackage{{graphicx}}
\\usepackage{{float}}
\\usepackage{{amsmath}}
\\usepackage{{amsfonts}}
\\usepackage{{amssymb}}
\\usepackage{{booktabs}}
\\usepackage{{longtable}}
\\usepackage{{array}}
\\usepackage{{multirow}}
\\usepackage{{multicol}}
\\usepackage{{xcolor}}
\\usepackage{{fancyhdr}}
\\usepackage{{hyperref}}
\\usepackage{{titlesec}}
\\usepackage{{enumitem}}
\\usepackage{{caption}}
\\usepackage{{subcaption}}

% Page setup
\\geometry{{margin=1in}}
\\pagestyle{{fancy}}
\\fancyhf{{}}
\\fancyhead[L]{{{title}}}
\\fancyhead[R]{{\\thepage}}
\\fancyfoot[C]{{Generated on \\today}}

% Colors
\\definecolor{{darkblue}}{{RGB}}{{0,51,102}}
\\definecolor{{lightblue}}{{RGB}}{{173,216,230}}
\\definecolor{{darkgreen}}{{RGB}}{{0,100,0}}
\\definecolor{{darkred}}{{RGB}}{{139,0,0}}

% Hyperref setup
\\hypersetup{{
    colorlinks=true,
    linkcolor=darkblue,
    filecolor=darkblue,
    urlcolor=darkblue,
    citecolor=darkblue
}}

% Title formatting
\\titleformat{{\\section}}{{\\Large\\bfseries\\color{{darkblue}}}}{{\\thesection}}{{1em}}{{}}
\\titleformat{{\\subsection}}{{\\large\\bfseries\\color{{darkblue}}}}{{\\thesubsection}}{{1em}}{{}}

\\begin{{document}}

"""
    
    def _generate_title_page(self, title: str, results: BacktestResults) -> str:
        """Generate title page."""
        backtest_metadata = results.backtest_metadata
        
        start_date = backtest_metadata.get('start_date', 'N/A')
        end_date = backtest_metadata.get('end_date', 'N/A')
        assets = backtest_metadata.get('assets', [])
        
        return f"""
\\begin{{titlepage}}
\\centering
\\vspace*{{2cm}}

{{\\Huge\\bfseries\\color{{darkblue}} {title} \\par}}
\\vspace{{1.5cm}}

{{\\Large Comprehensive Performance Analysis \\par}}
\\vspace{{2cm}}

\\begin{{tabular}}{{ll}}
\\textbf{{Analysis Period:}} & {start_date} to {end_date} \\\\
\\textbf{{Assets Analyzed:}} & {', '.join(assets)} \\\\
\\textbf{{Report Generated:}} & \\today \\\\
\\textbf{{Total Signals:}} & {backtest_metadata.get('total_signals', 0)} \\\\
\\textbf{{Total Trades:}} & {backtest_metadata.get('total_trades', 0)} \\\\
\\textbf{{Total Positions:}} & {backtest_metadata.get('total_positions', 0)} \\\\
\\end{{tabular}}

\\vfill

{{\\large\\textbf{{Disclaimer:}} This report is for educational and research purposes only. \\\\
Past performance does not guarantee future results. \\par}}

\\end{{titlepage}}

\\newpage
\\tableofcontents
\\newpage

"""
    
    def _generate_executive_summary(self, metrics: PerformanceMetrics) -> str:
        """Generate executive summary section."""
        return f"""
\\section{{Executive Summary}}

This report presents a comprehensive analysis of the delta-neutral basis trading strategy performance. The strategy employs statistical arbitrage techniques to exploit temporary price discrepancies between spot and perpetual futures markets while maintaining market-neutral exposure.

\\subsection{{Key Performance Highlights}}

\\begin{{itemize}}
\\item \\textbf{{Total Return:}} {metrics.total_return:.2%}
\\item \\textbf{{Annualized Return:}} {metrics.annualized_return:.2%}
\\item \\textbf{{Sharpe Ratio:}} {metrics.sharpe_ratio:.2f}
\\item \\textbf{{Maximum Drawdown:}} {metrics.max_drawdown:.2%}
\\item \\textbf{{Win Rate:}} {metrics.win_rate:.2%}
\\item \\textbf{{Total Trades:}} {metrics.total_trades}
\\end{{itemize}}

\\subsection{{Strategy Assessment}}

The delta-neutral basis trading strategy demonstrated {'strong' if metrics.sharpe_ratio > 1.5 else 'moderate' if metrics.sharpe_ratio > 1.0 else 'weak'} risk-adjusted performance with a Sharpe ratio of {metrics.sharpe_ratio:.2f}. The strategy maintained {'excellent' if metrics.max_drawdown < 0.05 else 'good' if metrics.max_drawdown < 0.10 else 'moderate'} risk control with a maximum drawdown of {metrics.max_drawdown:.2%}.

The win rate of {metrics.win_rate:.2%} indicates {'strong' if metrics.win_rate > 0.6 else 'moderate' if metrics.win_rate > 0.5 else 'challenging'} trade selection, while the profit factor of {metrics.profit_factor:.2f} suggests {'excellent' if metrics.profit_factor > 2.0 else 'good' if metrics.profit_factor > 1.5 else 'adequate'} risk-reward characteristics.

\\newpage

"""
    
    def _generate_strategy_overview(self, results: BacktestResults) -> str:
        """Generate strategy overview section."""
        config_params = results.config_params
        
        return f"""
\\section{{Strategy Overview}}

\\subsection{{Strategy Description}}

The delta-neutral basis trading strategy is a statistical arbitrage approach that exploits mean-reversion properties in the basis spread between spot and perpetual futures prices. The strategy maintains market-neutral exposure by simultaneously holding offsetting positions in spot and perpetual futures markets.

\\subsection{{Key Strategy Parameters}}

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{ll}}
\\toprule
\\textbf{{Parameter}} & \\textbf{{Value}} \\\\
\\midrule
Entry Threshold (Z-Score) & ±{config_params.get('z_entry', 2.0)} \\\\
Exit Threshold (Z-Score) & ±{config_params.get('z_exit', 0.5)} \\\\
Stop-Loss Threshold (Z-Score) & ±{config_params.get('z_stop', 4.0)} \\\\
Lookback Period & {config_params.get('lookback_hours', 336)} hours \\\\
Maximum Hold Period & {config_params.get('max_hold_hours', 336)} hours \\\\
Position Size & {config_params.get('notional_fraction', 0.5)*100:.0f}\\% of NAV \\\\
Perpetual Leverage & {config_params.get('perp_leverage', 3)}x \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Strategy Configuration Parameters}}
\\end{{table}}

\\subsection{{Signal Generation Logic}}

\\begin{{enumerate}}
\\item \\textbf{{Entry Signals:}} Generated when the z-score of the basis spread exceeds ±{config_params.get('z_entry', 2.0)} standard deviations
\\item \\textbf{{Exit Signals:}} Triggered when the z-score reverts to within ±{config_params.get('z_exit', 0.5)} standard deviations
\\item \\textbf{{Stop-Loss:}} Activated if the z-score moves further against the position beyond ±{config_params.get('z_stop', 4.0)} standard deviations
\\item \\textbf{{Time Exit:}} Positions are automatically closed after {config_params.get('max_hold_hours', 336)} hours regardless of z-score level
\\end{{enumerate}}

\\newpage

"""
    
    def _generate_performance_analysis(self, metrics: PerformanceMetrics, 
                                     visualizations: Dict[str, str]) -> str:
        """Generate performance analysis section."""
        content = f"""
\\section{{Performance Analysis}}

\\subsection{{Return Metrics}}

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lr}}
\\toprule
\\textbf{{Metric}} & \\textbf{{Value}} \\\\
\\midrule
Total Return & {metrics.total_return:.2%} \\\\
Annualized Return & {metrics.annualized_return:.2%} \\\\
Excess Return (vs Risk-Free) & {metrics.excess_return:.2%} \\\\
Best Month & {metrics.best_month:.2%} \\\\
Worst Month & {metrics.worst_month:.2%} \\\\
Monthly Win Rate & {metrics.monthly_win_rate:.2%} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Return Performance Metrics}}
\\end{{table}}

\\subsection{{Risk-Adjusted Performance}}

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lr}}
\\toprule
\\textbf{{Metric}} & \\textbf{{Value}} \\\\
\\midrule
Sharpe Ratio & {metrics.sharpe_ratio:.3f} \\\\
Sortino Ratio & {metrics.sortino_ratio:.3f} \\\\
Calmar Ratio & {metrics.calmar_ratio:.3f} \\\\
Omega Ratio & {metrics.omega_ratio:.3f} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Risk-Adjusted Performance Metrics}}
\\end{{table}}

"""
        
        # Add equity curve visualization if available
        if 'equity_curve' in visualizations:
            equity_path = Path(visualizations['equity_curve'])
            if equity_path.exists():
                content += f"""
\\subsection{{Equity Curve Analysis}}

\\begin{{figure}}[H]
\\centering
\\includegraphics[width=\\textwidth]{{{equity_path.name}}}
\\caption{{Portfolio Equity Curve and Drawdown Analysis}}
\\label{{fig:equity_curve}}
\\end{{figure}}

The equity curve demonstrates the portfolio's performance over time, showing both the net asset value progression and drawdown periods. The lower panel illustrates the magnitude and duration of drawdowns, providing insight into the strategy's risk characteristics.

"""
        
        # Add performance dashboard if available
        if 'performance_dashboard' in visualizations:
            dashboard_path = Path(visualizations['performance_dashboard'])
            if dashboard_path.exists():
                content += f"""
\\subsection{{Performance Dashboard}}

\\begin{{figure}}[H]
\\centering
\\includegraphics[width=\\textwidth]{{{dashboard_path.name}}}
\\caption{{Comprehensive Performance Dashboard}}
\\label{{fig:dashboard}}
\\end{{figure}}

The performance dashboard provides a comprehensive overview of key metrics, including equity progression, drawdown analysis, monthly returns heatmap, and risk characteristics visualization.

"""
        
        content += "\\newpage\n\n"
        return content
    
    def _generate_risk_analysis(self, metrics: PerformanceMetrics, 
                              visualizations: Dict[str, str]) -> str:
        """Generate risk analysis section."""
        content = f"""
\\section{{Risk Analysis}}

\\subsection{{Risk Metrics}}

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lr}}
\\toprule
\\textbf{{Metric}} & \\textbf{{Value}} \\\\
\\midrule
Volatility (Annualized) & {metrics.volatility:.2%} \\\\
Downside Volatility & {metrics.downside_volatility:.2%} \\\\
Maximum Drawdown & {metrics.max_drawdown:.2%} \\\\
Max Drawdown Duration & {metrics.max_drawdown_duration} periods \\\\
Value at Risk (95\\%) & {metrics.var_95:.2%} \\\\
Conditional VaR (95\\%) & {metrics.cvar_95:.2%} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Risk Assessment Metrics}}
\\end{{table}}

\\subsection{{Risk Assessment}}

The strategy exhibits {'low' if metrics.volatility < 0.15 else 'moderate' if metrics.volatility < 0.25 else 'high'} volatility at {metrics.volatility:.2%} annualized. The maximum drawdown of {metrics.max_drawdown:.2%} indicates {'excellent' if metrics.max_drawdown < 0.05 else 'good' if metrics.max_drawdown < 0.10 else 'moderate'} downside protection.

The downside volatility of {metrics.downside_volatility:.2%} compared to total volatility of {metrics.volatility:.2%} suggests {'asymmetric' if metrics.downside_volatility < metrics.volatility * 0.8 else 'symmetric'} return distribution characteristics.

"""
        
        # Add drawdown analysis if available
        if 'drawdown_analysis' in visualizations:
            drawdown_path = Path(visualizations['drawdown_analysis'])
            if drawdown_path.exists():
                content += f"""
\\subsection{{Drawdown Analysis}}

\\begin{{figure}}[H]
\\centering
\\includegraphics[width=\\textwidth]{{{drawdown_path.name}}}
\\caption{{Detailed Drawdown Analysis}}
\\label{{fig:drawdown}}
\\end{{figure}}

The drawdown analysis provides detailed insights into the strategy's risk characteristics, including drawdown distribution, underwater periods, and recovery time analysis.

"""
        
        content += "\\newpage\n\n"
        return content
    
    def _generate_trading_analysis(self, results: BacktestResults, metrics: PerformanceMetrics) -> str:
        """Generate trading analysis section."""
        content = f"""
\\section{{Trading Analysis}}

\\subsection{{Trading Performance Metrics}}

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lr}}
\\toprule
\\textbf{{Metric}} & \\textbf{{Value}} \\\\
\\midrule
Total Trades & {metrics.total_trades} \\\\
Win Rate & {metrics.win_rate:.2%} \\\\
Profit Factor & {metrics.profit_factor:.2f} \\\\
Average Win & \\${metrics.avg_win:.2f} \\\\
Average Loss & \\${metrics.avg_loss:.2f} \\\\
Average Trade Duration & {metrics.avg_trade_duration:.1f} hours \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Trading Performance Statistics}}
\\end{{table}}

\\subsection{{Cost Analysis}}

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lr}}
\\toprule
\\textbf{{Cost Component}} & \\textbf{{Amount}} \\\\
\\midrule
Total Trading Fees & \\${metrics.total_fees:.2f} \\\\
Total Slippage Costs & \\${metrics.total_slippage:.2f} \\\\
Net Funding Payments & \\${metrics.total_funding:.2f} \\\\
Total Cost Ratio & {metrics.cost_ratio:.2%} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Trading Cost Breakdown}}
\\end{{table}}

"""
        
        # Add trade distribution analysis if available
        if not results.positions.empty:
            positions_df = results.positions
            completed = positions_df[positions_df['status'].isin(['closed', 'stopped'])]
            
            if not completed.empty:
                # Asset breakdown if available
                if 'asset' in completed.columns:
                    content += "\\subsection{Asset Performance Breakdown}\n\n"
                    content += "\\begin{table}[H]\n\\centering\n"
                    content += "\\begin{tabular}{lrrr}\n"
                    content += "\\toprule\n"
                    content += "\\textbf{Asset} & \\textbf{Trades} & \\textbf{Win Rate} & \\textbf{Total P\\&L} \\\\\n"
                    content += "\\midrule\n"
                    
                    for asset in completed['asset'].unique():
                        asset_trades = completed[completed['asset'] == asset]
                        asset_pnl = asset_trades['pnl'].sum()
                        asset_wins = (asset_trades['pnl'] > 0).sum()
                        asset_win_rate = asset_wins / len(asset_trades) if len(asset_trades) > 0 else 0
                        
                        content += f"{asset} & {len(asset_trades)} & {asset_win_rate:.2%} & \\${asset_pnl:.2f} \\\\\n"
                    
                    content += "\\bottomrule\n"
                    content += "\\end{tabular}\n"
                    content += "\\caption{Performance by Asset}\n"
                    content += "\\end{table}\n\n"
        
        content += "\\newpage\n\n"
        return content
    
    def _generate_detailed_results(self, results: BacktestResults) -> str:
        """Generate detailed results section."""
        content = """
\\section{Detailed Results}

\\subsection{Backtest Configuration}

The backtest was conducted using the following configuration parameters and market conditions:

"""
        
        # Add configuration table
        config_params = results.config_params
        backtest_metadata = results.backtest_metadata
        
        content += "\\begin{table}[H]\n\\centering\n"
        content += "\\begin{tabular}{ll}\n"
        content += "\\toprule\n"
        content += "\\textbf{Parameter} & \\textbf{Value} \\\\\n"
        content += "\\midrule\n"
        
        for key, value in config_params.items():
            content += f"{key.replace('_', ' ').title()} & {value} \\\\\n"
        
        content += "\\bottomrule\n"
        content += "\\end{tabular}\n"
        content += "\\caption{Backtest Configuration Parameters}\n"
        content += "\\end{table}\n\n"
        
        # Add data summary
        content += "\\subsection{Data Summary}\n\n"
        content += "\\begin{table}[H]\n\\centering\n"
        content += "\\begin{tabular}{lr}\n"
        content += "\\toprule\n"
        content += "\\textbf{Data Component} & \\textbf{Count} \\\\\n"
        content += "\\midrule\n"
        content += f"Equity Curve Points & {len(results.equity_curve)} \\\\\n"
        content += f"Total Trades & {len(results.trades)} \\\\\n"
        content += f"Total Positions & {len(results.positions)} \\\\\n"
        content += f"Funding Payments & {len(results.funding_payments)} \\\\\n"
        content += f"Signals Generated & {len(results.signals)} \\\\\n"
        content += "\\bottomrule\n"
        content += "\\end{tabular}\n"
        content += "\\caption{Backtest Data Summary}\n"
        content += "\\end{table}\n\n"
        
        content += "\\newpage\n\n"
        return content
    
    def _generate_appendices(self, results: BacktestResults, metrics: PerformanceMetrics) -> str:
        """Generate appendices section."""
        content = """
\\section{Appendices}

\\subsection{Appendix A: Methodology}

The delta-neutral basis trading strategy employs the following methodology:

\\begin{enumerate}
\\item \\textbf{Data Collection:} Historical price data is collected for both spot and perpetual futures markets
\\item \\textbf{Basis Calculation:} The basis spread is calculated as the difference between perpetual and spot prices
\\item \\textbf{Statistical Analysis:} Z-scores are computed using a rolling window to identify statistical anomalies
\\item \\textbf{Signal Generation:} Entry and exit signals are generated based on z-score thresholds
\\item \\textbf{Position Management:} Delta-neutral positions are established using spot and perpetual futures
\\item \\textbf{Risk Management:} Stop-losses and time-based exits ensure controlled risk exposure
\\end{enumerate}

\\subsection{Appendix B: Risk Disclosures}

\\begin{itemize}
\\item Past performance does not guarantee future results
\\item The strategy involves leveraged positions which amplify both gains and losses
\\item Market conditions may change, affecting strategy performance
\\item Funding rates and trading costs can impact profitability
\\item Regulatory changes may affect market structure and strategy viability
\\end{itemize}

\\subsection{Appendix C: Technical Notes}

\\begin{itemize}
\\item All calculations assume perfect execution at specified prices
\\item Trading costs include estimated fees and slippage based on historical data
\\item Funding payments are calculated based on historical funding rates
\\item Performance metrics follow industry-standard definitions
\\item Risk metrics are calculated using standard statistical methods
\\end{itemize}

"""
        return content
    
    def _generate_document_footer(self) -> str:
        """Generate document footer."""
        return """
\\end{document}
"""
    
    def _compile_latex_to_pdf(self, tex_filepath: Path) -> Optional[str]:
        """
        Compile LaTeX file to PDF.
        
        Args:
            tex_filepath: Path to LaTeX file
            
        Returns:
            Path to generated PDF or None if failed
        """
        try:
            # Change to output directory for compilation
            original_cwd = Path.cwd()
            os.chdir(self.output_dir)
            
            # Run pdflatex twice for proper cross-references
            for i in range(2):
                result = subprocess.run(
                    ['pdflatex', '-interaction=nonstopmode', tex_filepath.name],
                    capture_output=True,
                    text=True,
                    cwd=self.output_dir
                )
                
                if result.returncode != 0:
                    self.logger.error(f"LaTeX compilation failed (run {i+1}): {result.stderr}")
                    os.chdir(original_cwd)
                    return None
            
            # Return to original directory
            os.chdir(original_cwd)
            
            # Check if PDF was generated
            pdf_filepath = tex_filepath.with_suffix('.pdf')
            if pdf_filepath.exists():
                return str(pdf_filepath)
            else:
                self.logger.error("PDF file not found after compilation")
                return None
                
        except Exception as e:
            self.logger.error(f"Error compiling LaTeX: {e}")
            try:
                os.chdir(original_cwd)
            except:
                pass
            return None
    
    def _check_latex_availability(self) -> bool:
        """Check if LaTeX is available on the system."""
        try:
            result = subprocess.run(['pdflatex', '--version'], 
                                  capture_output=True, text=True)
            return result.returncode == 0
        except FileNotFoundError:
            self.logger.warning("LaTeX (pdflatex) not found on system")
            return False
        except Exception as e:
            self.logger.warning(f"Error checking LaTeX availability: {e}")
            return False