#!/usr/bin/env python3
"""
Main execution script for the Delta Basis Trading System.

This script provides a command-line interface to run the complete
trading strategy pipeline from data collection to report generation.

Usage:
    python main.py --mode all              # Run complete pipeline
    python main.py --mode collect          # Data collection only
    python main.py --mode process          # Data processing only
    python main.py --mode backtest         # Backtesting only
    python main.py --mode report           # Reporting only
    python main.py --config custom.yaml   # Use custom config
    python main.py --help                 # Show help
"""

import argparse
import sys
import os
from pathlib import Path
import logging
from datetime import datetime
import traceback

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import system components
# Add current directory to path for imports
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from data.data_collector import DataCollector
from processing.data_processor import DataProcessor
from signals.signal_generator import SignalGenerator
from backtest.backtest_engine import BacktestEngine
from reporting.performance_analyzer import PerformanceAnalyzer
from reporting.visualizer import Visualizer
from reporting.results_exporter import ResultsExporter
from reporting.report_generator import ReportGenerator
from validation.pipeline_validator import PipelineValidator


class DeltaBasisTradingSystem:
    """
    Main orchestrator for the Delta Basis Trading System.
    
    This class coordinates the complete pipeline from data collection
    through backtesting to performance analysis and reporting.
    """
    
    def __init__(self, config_path: str = "config.yaml", data_dir: str = "../data"):
        """
        Initialize the trading system.
        
        Args:
            config_path: Path to configuration file
            data_dir: Base directory for data storage
        """
        self.config_path = config_path
        self.data_dir = Path(data_dir)
        
        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)
        
        try:
            # Load configuration
            self.config = Config(config_path)
            self.logger.info(f"Configuration loaded from {config_path}")
            
            # Initialize components
            self._initialize_components()
            
        except Exception as e:
            self.logger.error(f"Failed to initialize system: {e}")
            raise
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        # Create logs directory
        log_dir = Path("../logs")
        log_dir.mkdir(exist_ok=True)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format=log_format,
            handlers=[
                logging.FileHandler(log_dir / f"delta_basis_{datetime.now().strftime('%Y%m%d')}.log"),
                logging.StreamHandler(sys.stdout)
            ]
        )
    
    def _initialize_components(self):
        """Initialize all system components."""
        self.logger.info("Initializing system components...")
        
        # Data components
        self.data_collector = DataCollector(self.config, str(self.data_dir))
        self.data_processor = DataProcessor(self.config, str(self.data_dir))
        
        # Trading components
        self.signal_generator = SignalGenerator(self.config, str(self.data_dir))
        self.backtest_engine = BacktestEngine(self.config, str(self.data_dir))
        
        # Analysis components
        self.performance_analyzer = PerformanceAnalyzer()
        self.visualizer = Visualizer(str(self.data_dir.parent / "figs"))
        self.results_exporter = ResultsExporter(str(self.data_dir / "results"))
        self.report_generator = ReportGenerator(str(self.data_dir.parent))
        
        # Validation components
        self.pipeline_validator = PipelineValidator(self.config)
        
        self.logger.info("All components initialized successfully")
    
    def run_data_collection(self) -> bool:
        """
        Run data collection from configured exchanges.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.logger.info("=" * 60)
            self.logger.info("STARTING DATA COLLECTION")
            self.logger.info("=" * 60)
            
            # Check existing data
            data_summary = self.data_collector.get_data_summary()
            self.logger.info(f"Current data files: {len(data_summary['files'])}")
            
            # Collect new data
            self.logger.info("Collecting market data from exchanges...")
            raw_data = self.data_collector.collect_all_data()
            
            if raw_data:
                total_records = sum(
                    len(asset_data) for exchange_data in raw_data.values()
                    for market_data in exchange_data.values()
                    for asset_data in market_data.values()
                )
                self.logger.info(f"Data collection completed: {total_records:,} total records")
                
                # Validate data quality
                validation_results = self.data_collector.validate_data_quality()
                self.logger.info(f"Data validation status: {validation_results['overall_status']}")
                
                if validation_results['issues']:
                    self.logger.warning(f"Data quality issues found: {len(validation_results['issues'])}")
                    for issue in validation_results['issues'][:5]:  # Show first 5
                        self.logger.warning(f"  - {issue}")
                
                return True
            else:
                self.logger.error("No data collected")
                return False
                
        except Exception as e:
            self.logger.error(f"Data collection failed: {e}")
            self.logger.debug(traceback.format_exc())
            return False
    
    def run_data_processing(self) -> dict:
        """
        Run data processing to calculate basis spreads and indicators.
        
        Returns:
            Dictionary with processed data or empty dict if failed
        """
        try:
            self.logger.info("=" * 60)
            self.logger.info("STARTING DATA PROCESSING")
            self.logger.info("=" * 60)
            
            # Process all data
            self.logger.info("Processing market data...")
            processed_data = self.data_processor.process_all_data()
            
            if processed_data:
                total_records = sum(len(data) for data in processed_data.values())
                self.logger.info(f"Data processing completed: {total_records:,} processed records")
                
                # Log processing statistics
                for asset, data in processed_data.items():
                    valid_z_scores = data['z_score'].dropna() if 'z_score' in data.columns else []
                    self.logger.info(f"  {asset}: {len(data):,} records, {len(valid_z_scores):,} valid z-scores")
                
                return processed_data
            else:
                self.logger.error("No processed data generated")
                return {}
                
        except Exception as e:
            self.logger.error(f"Data processing failed: {e}")
            self.logger.debug(traceback.format_exc())
            return {}
    
    def run_backtesting(self, processed_data: dict) -> object:
        """
        Run backtesting simulation.
        
        Args:
            processed_data: Dictionary with processed market data
            
        Returns:
            BacktestResults object or None if failed
        """
        try:
            self.logger.info("=" * 60)
            self.logger.info("STARTING BACKTESTING")
            self.logger.info("=" * 60)
            
            if not processed_data:
                self.logger.error("No processed data available for backtesting")
                return None
            
            # Load or create funding data
            funding_data = self._load_funding_data()
            
            # Run backtest
            self.logger.info("Running backtesting simulation...")
            backtest_results = self.backtest_engine.run_backtest(processed_data, funding_data)
            
            if backtest_results:
                # Log basic results
                self.logger.info("Backtesting completed successfully")
                self.logger.info(f"  Equity curve points: {len(backtest_results.equity_curve):,}")
                self.logger.info(f"  Total trades: {len(backtest_results.trades):,}")
                self.logger.info(f"  Total positions: {len(backtest_results.positions):,}")
                self.logger.info(f"  Funding payments: {len(backtest_results.funding_payments):,}")
                
                return backtest_results
            else:
                self.logger.error("Backtesting failed to generate results")
                return None
                
        except Exception as e:
            self.logger.error(f"Backtesting failed: {e}")
            self.logger.debug(traceback.format_exc())
            return None
    
    def run_reporting(self, backtest_results: object, processed_data: dict = None) -> bool:
        """
        Generate comprehensive reports and analysis.
        
        Args:
            backtest_results: BacktestResults object
            processed_data: Optional processed data for additional analysis
            
        Returns:
            True if successful, False otherwise
        """
        try:
            self.logger.info("=" * 60)
            self.logger.info("STARTING REPORTING")
            self.logger.info("=" * 60)
            
            if not backtest_results:
                self.logger.error("No backtest results available for reporting")
                return False
            
            # Calculate performance metrics
            self.logger.info("Calculating performance metrics...")
            performance_metrics = self.performance_analyzer.calculate_metrics(backtest_results)
            
            # Log key metrics
            self.logger.info("Key Performance Metrics:")
            self.logger.info(f"  Total Return: {performance_metrics.total_return:.2%}")
            self.logger.info(f"  Sharpe Ratio: {performance_metrics.sharpe_ratio:.2f}")
            self.logger.info(f"  Max Drawdown: {performance_metrics.max_drawdown:.2%}")
            self.logger.info(f"  Win Rate: {performance_metrics.win_rate:.2%}")
            
            # Generate visualizations
            self.logger.info("Creating visualizations...")
            visualizations = self.visualizer.create_all_visualizations(
                backtest_results, performance_metrics, processed_data
            )
            self.logger.info(f"Generated {len(visualizations)} visualizations")
            
            # Export results
            self.logger.info("Exporting results...")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            exported_files = self.results_exporter.export_all_results(
                backtest_results, performance_metrics, timestamp
            )
            self.logger.info(f"Exported {len(exported_files)} result files")
            
            # Generate PDF report
            if self.report_generator.latex_available:
                self.logger.info("Generating PDF report...")
                pdf_path = self.report_generator.generate_comprehensive_report(
                    backtest_results, performance_metrics, visualizations,
                    "Delta Basis Trading Strategy Analysis", timestamp
                )
                if pdf_path:
                    self.logger.info(f"PDF report generated: {pdf_path}")
                else:
                    self.logger.warning("PDF report generation failed")
            else:
                self.logger.warning("LaTeX not available - PDF report skipped")
            
            # Create export manifest
            manifest_path = self.results_exporter.create_export_manifest(exported_files, timestamp)
            self.logger.info(f"Export manifest created: {manifest_path}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Reporting failed: {e}")
            self.logger.debug(traceback.format_exc())
            return False
    
    def _load_funding_data(self) -> dict:
        """Load or create funding rate data."""
        try:
            # Try to load existing funding data
            funding_data = {}
            
            for asset in self.config.get_assets():
                for exchange in self.config.get_exchanges():
                    funding_df = self.data_collector.load_raw_data(exchange, asset, 'funding')
                    if funding_df is not None and not funding_df.empty:
                        if asset not in funding_data:
                            funding_data[asset] = funding_df
                        else:
                            # Combine funding data from multiple exchanges
                            funding_data[asset] = pd.concat([funding_data[asset], funding_df], 
                                                          ignore_index=True)
            
            if not funding_data:
                self.logger.warning("No funding data found, creating sample data")
                # Create sample funding data for demonstration
                import pandas as pd
                import numpy as np
                
                for asset in self.config.get_assets():
                    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='8H')
                    funding_data[asset] = pd.DataFrame({
                        'datetime': dates,
                        'funding_rate': np.random.normal(0.0001, 0.0005, len(dates)),
                        'asset': asset
                    })
            
            return funding_data
            
        except Exception as e:
            self.logger.error(f"Error loading funding data: {e}")
            return {}
    
    def run_complete_pipeline(self) -> bool:
        """
        Run the complete trading system pipeline with validation.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.logger.info("🚀 STARTING COMPLETE DELTA BASIS TRADING PIPELINE")
            self.logger.info("=" * 80)
            
            start_time = datetime.now()
            
            # Step 1: Data Collection
            self.logger.info("📊 Step 1: Data Collection")
            raw_data = {}
            if not self.run_data_collection():
                self.logger.error("Pipeline failed at data collection step")
                return False
            
            # Load raw data for validation
            try:
                for exchange in self.config.get_exchanges():
                    exchange_data = {'spot': {}, 'perp': {}, 'funding': {}}
                    for asset in self.config.get_assets():
                        for market_type in ['spot', 'perp', 'funding']:
                            data = self.data_collector.load_raw_data(exchange, asset, market_type)
                            if data is not None and not data.empty:
                                exchange_data[market_type][asset] = data
                    raw_data[exchange] = exchange_data
            except Exception as e:
                self.logger.warning(f"Could not load raw data for validation: {e}")
            
            # Step 2: Data Processing
            self.logger.info("⚙️  Step 2: Data Processing")
            processed_data = self.run_data_processing()
            if not processed_data:
                self.logger.error("Pipeline failed at data processing step")
                return False
            
            # Step 3: Signal Generation
            self.logger.info("🎯 Step 3: Signal Generation")
            signals = self.signal_generator.generate_signals(processed_data)
            if not signals:
                self.logger.error("Pipeline failed at signal generation step")
                return False
            
            # Step 4: Backtesting
            self.logger.info("💹 Step 4: Backtesting")
            backtest_results = self.run_backtesting(processed_data)
            if not backtest_results:
                self.logger.error("Pipeline failed at backtesting step")
                return False
            
            # Step 5: Pipeline Validation
            self.logger.info("✅ Step 5: Pipeline Validation")
            validation_report = self.pipeline_validator.validate_complete_pipeline(
                raw_data, processed_data, signals, backtest_results
            )
            
            # Save validation report
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            validation_path = self.data_dir / "results" / f"validation_report_{timestamp}.json"
            self.pipeline_validator.save_validation_report(validation_report, str(validation_path))
            
            # Log validation summary
            validation_summary = self.pipeline_validator.generate_validation_summary(validation_report)
            self.logger.info("Pipeline Validation Results:")
            for line in validation_summary.split('\n'):
                if line.strip():
                    self.logger.info(line)
            
            # Check validation status
            if validation_report['overall_status'] == 'fail':
                self.logger.error("Pipeline validation failed - critical issues found")
                return False
            elif validation_report['overall_status'] == 'warning':
                self.logger.warning("Pipeline validation passed with warnings")
            
            # Step 6: Reporting
            self.logger.info("📈 Step 6: Reporting")
            if not self.run_reporting(backtest_results, processed_data):
                self.logger.error("Pipeline failed at reporting step")
                return False
            
            # Pipeline completed successfully
            end_time = datetime.now()
            duration = end_time - start_time
            
            self.logger.info("=" * 80)
            self.logger.info("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
            self.logger.info(f"⏱️  Total execution time: {duration}")
            self.logger.info(f"📋 Validation status: {validation_report['overall_status']}")
            self.logger.info("=" * 80)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Pipeline execution failed: {e}")
            self.logger.debug(traceback.format_exc())
            return False


def main():
    """Main entry point for the command-line interface."""
    parser = argparse.ArgumentParser(
        description="Delta Basis Trading System - Complete Statistical Arbitrage Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode all                    # Run complete pipeline
  python main.py --mode collect                # Data collection only
  python main.py --mode process                # Data processing only
  python main.py --mode backtest               # Backtesting only
  python main.py --mode report                 # Reporting only
  python main.py --mode benchmark              # Performance benchmarking
  python main.py --config custom_config.yaml  # Use custom configuration
        """
    )
    
    parser.add_argument(
        '--mode', 
        choices=['all', 'collect', 'process', 'backtest', 'report', 'benchmark'],
        default='all',
        help='Execution mode (default: all)'
    )
    
    parser.add_argument(
        '--config',
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )
    
    parser.add_argument(
        '--data-dir',
        default='../data',
        help='Base directory for data storage (default: ../data)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize system
        print("🔧 Initializing Delta Basis Trading System...")
        system = DeltaBasisTradingSystem(args.config, args.data_dir)
        
        # Execute based on mode
        success = False
        
        if args.mode == 'all':
            success = system.run_complete_pipeline()
        
        elif args.mode == 'collect':
            success = system.run_data_collection()
        
        elif args.mode == 'process':
            processed_data = system.run_data_processing()
            success = bool(processed_data)
        
        elif args.mode == 'backtest':
            # Load processed data
            processed_data = system.data_processor.load_processed_data()
            if processed_data:
                backtest_results = system.run_backtesting(processed_data)
                success = bool(backtest_results)
            else:
                print("❌ No processed data available. Run processing first.")
                success = False
        
        elif args.mode == 'report':
            # This mode requires existing backtest results
            print("📊 Report generation requires existing backtest results.")
            print("💡 Run with --mode all or --mode backtest first.")
            success = False
        
        elif args.mode == 'benchmark':
            # Run performance benchmarking
            from benchmark import PerformanceBenchmark
            print("🏃 Running performance benchmarking...")
            benchmark = PerformanceBenchmark(system.config, args.data_dir)
            results = benchmark.run_comprehensive_benchmark()
            success = bool(results)
        
        # Exit with appropriate code
        if success:
            print("✅ Execution completed successfully!")
            sys.exit(0)
        else:
            print("❌ Execution failed!")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⚠️  Execution interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"💥 Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()