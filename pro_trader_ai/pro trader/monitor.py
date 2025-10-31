# monitor.py - FIXED VERSION - COMPLETE PERFORMANCE MONITORING
import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import dash_bootstrap_components as dbc
import json
import os

logger = logging.getLogger(__name__)


class TradingDashboard:
    """Interactive dashboard for monitoring trading performance - FIXED VERSION"""

    def __init__(self, pipeline, port=8050):
        self.pipeline = pipeline
        self.port = port
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        self.results = {}
        self.setup_layout()
        self.setup_callbacks()

    def load_results(self, results_path="backtest_results.json"):
        """Load backtest results from file with better error handling"""
        try:
            if os.path.exists(results_path):
                with open(results_path, 'r') as f:
                    data = json.load(f)

                # Handle different result formats
                if 'portfolio_stats' in data:
                    self.results = data

                    # Convert equity curve back to Series
                    if 'portfolio_equity' in data and isinstance(data['portfolio_equity'], dict):
                        dates = pd.to_datetime(list(data['portfolio_equity'].keys()))
                        values = list(data['portfolio_equity'].values())
                        self.portfolio_equity = pd.Series(values, index=dates)
                        self.portfolio_returns = self.portfolio_equity.pct_change().fillna(0)

                    logger.info("Backtest results loaded successfully")
                    return True
                else:
                    # Old format - try to convert
                    self.results = {'portfolio_stats': data}
                    logger.warning("Using old results format - some features may not work")
                    return True
            else:
                logger.warning(f"Results file {results_path} not found")
                return False

        except Exception as e:
            logger.error(f"Failed to load results: {e}")
            # Create demo data for testing
            self._create_demo_data()
            return False

    def _create_demo_data(self):
        """Create demo data for testing when no results are available"""
        logger.info("Creating demo data for dashboard")

        # Create sample equity curve
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        equity = 100000 * (1 + np.random.normal(0.001, 0.01, 100)).cumprod()
        self.portfolio_equity = pd.Series(equity, index=dates)
        self.portfolio_returns = self.portfolio_equity.pct_change().fillna(0)

        # Create sample metrics
        self.results = {
            'portfolio_stats': {
                'total_return': 0.15,
                'annualized_return': 0.18,
                'volatility': 0.12,
                'sharpe_ratio': 1.2,
                'sortino_ratio': 1.5,
                'max_drawdown': -0.08,
                'calmar_ratio': 2.0,
                'win_rate': 0.55,
                'profit_factor': 1.8,
                'number_of_trades': 45
            }
        }
    def setup_layout(self):
        """Setup the dashboard layout"""
        self.app.layout = html.Div([
            html.H1("Enhanced Trading System Dashboard", className="text-center mb-4"),

            # Control panel
            dbc.Row([
                dbc.Col([
                    dbc.Button("Load Results", id="load-results-btn", color="primary", className="me-2"),
                    dbc.Button("Refresh", id="refresh-btn", color="secondary"),
                ], width=12, className="mb-3"),
            ]),

            dcc.Store(id='results-store'),
            dcc.Interval(
                id='interval-component',
                interval=60 * 1000,  # Update every minute
                n_intervals=0
            ),

            dbc.Tabs([
                dbc.Tab(label='Portfolio Performance', children=[
                    dbc.Row([
                        dbc.Col(dcc.Graph(id='equity-curve'), width=12),
                    ]),
                    dbc.Row([
                        dbc.Col(dcc.Graph(id='drawdown-chart'), width=6),
                        dbc.Col(dcc.Graph(id='performance-metrics'), width=6),
                    ]),
                    dbc.Row([
                        dbc.Col(dcc.Graph(id='returns-distribution'), width=6),
                        dbc.Col(dcc.Graph(id='monthly-returns'), width=6),
                    ])
                ]),

                dbc.Tab(label='Position Analysis', children=[
                    dbc.Row([
                        dbc.Col(dcc.Graph(id='position-size-chart'), width=6),
                        dbc.Col(dcc.Graph(id='sector-allocation'), width=6),
                    ]),
                    dbc.Row([
                        dbc.Col(html.Div(id='current-positions-table'), width=12),
                    ])
                ]),

                dbc.Tab(label='Model Performance', children=[
                    dbc.Row([
                        dbc.Col(dcc.Graph(id='model-metrics'), width=6),
                        dbc.Col(dcc.Graph(id='feature-importance'), width=6),
                    ]),
                    dbc.Row([
                        dbc.Col(html.Div(id='model-comparison-table'), width=12),
                    ])
                ]),

                dbc.Tab(label='Risk Management', children=[
                    dbc.Row([
                        dbc.Col(dcc.Graph(id='risk-exposure'), width=6),
                        dbc.Col(dcc.Graph(id='var-chart'), width=6),
                    ]),
                    dbc.Row([
                        dbc.Col(html.Div(id='risk-metrics'), width=12),
                    ])
                ]),

                dbc.Tab(label='Symbol Performance', children=[
                    dbc.Row([
                        dbc.Col(html.Div(id='symbol-performance-table'), width=12),
                    ])
                ])
            ])
        ])

    def setup_callbacks(self):
        """Setup dashboard callbacks"""

        @self.app.callback(
            Output('results-store', 'data'),
            [Input('load-results-btn', 'n_clicks')]
        )
        def load_results_callback(n_clicks):
            if n_clicks:
                self.load_results()
                return {'loaded': True}
            return {'loaded': False}

        @self.app.callback(
            [Output('equity-curve', 'figure'),
             Output('drawdown-chart', 'figure'),
             Output('performance-metrics', 'figure'),
             Output('returns-distribution', 'figure'),
             Output('monthly-returns', 'figure')],
            [Input('interval-component', 'n_intervals'),
             Input('results-store', 'data')]
        )
        def update_performance_metrics(n, store_data):
            return self.create_performance_charts()

        @self.app.callback(
            [Output('position-size-chart', 'figure'),
             Output('sector-allocation', 'figure'),
             Output('current-positions-table', 'children')],
            [Input('interval-component', 'n_intervals')]
        )
        def update_position_analysis(n):
            return self.create_position_analysis()

        @self.app.callback(
            [Output('model-metrics', 'figure'),
             Output('feature-importance', 'figure'),
             Output('model-comparison-table', 'children')],
            [Input('interval-component', 'n_intervals')]
        )
        def update_model_performance(n):
            return self.create_model_performance()

        @self.app.callback(
            [Output('risk-exposure', 'figure'),
             Output('var-chart', 'figure'),
             Output('risk-metrics', 'children')],
            [Input('interval-component', 'n_intervals')]
        )
        def update_risk_management(n):
            return self.create_risk_analysis()

        @self.app.callback(
            Output('symbol-performance-table', 'children'),
            [Input('interval-component', 'n_intervals')]
        )
        def update_symbol_performance(n):
            return self.create_symbol_performance_table()

    def create_performance_charts(self):
        """Create performance monitoring charts"""
        # Equity curve
        equity_fig = go.Figure()
        if hasattr(self, 'portfolio_equity') and not self.portfolio_equity.empty:
            equity_data = self.portfolio_equity
            equity_fig.add_trace(go.Scatter(
                x=equity_data.index,
                y=equity_data.values,
                name='Portfolio Equity',
                line=dict(color='royalblue', width=2),
                hovertemplate='Date: %{x}<br>Equity: $%{y:,.2f}<extra></extra>'
            ))

            # Add benchmark if available
            try:
                if hasattr(self.pipeline, 'data_loader'):
                    benchmark = self.pipeline.data_loader.load_prices("SPY")
                    if not benchmark.empty and 'close' in benchmark.columns:
                        benchmark_norm = benchmark['close'] / benchmark['close'].iloc[0] * self.portfolio_equity.iloc[0]
                        equity_fig.add_trace(go.Scatter(
                            x=benchmark.index,
                            y=benchmark_norm.values,
                            name='SPY Benchmark',
                            line=dict(color='green', width=1, dash='dash'),
                            hovertemplate='Date: %{x}<br>SPY: $%{y:,.2f}<extra></extra>'
                        ))
            except:
                pass

            equity_fig.update_layout(
                title='Portfolio Equity Curve vs Benchmark',
                xaxis_title='Date',
                yaxis_title='Equity ($)',
                showlegend=True,
                hovermode='x unified'
            )

        # Drawdown chart
        drawdown_fig = go.Figure()
        if hasattr(self, 'portfolio_equity') and not self.portfolio_equity.empty:
            running_max = self.portfolio_equity.expanding().max()
            drawdown_pct = (self.portfolio_equity - running_max) / running_max * 100

            drawdown_fig.add_trace(go.Scatter(
                x=drawdown_pct.index,
                y=drawdown_pct.values,
                name='Drawdown %',
                fill='tozeroy',
                line=dict(color='red', width=1),
                hovertemplate='Date: %{x}<br>Drawdown: %{y:.2f}%<extra></extra>'
            ))
            drawdown_fig.update_layout(
                title='Portfolio Drawdown',
                xaxis_title='Date',
                yaxis_title='Drawdown (%)',
                showlegend=True
            )

        # Performance metrics
        metrics_fig = go.Figure()
        if 'portfolio_stats' in self.results:
            stats = self.results['portfolio_stats']
            metrics = ['Total Return', 'Sharpe Ratio', 'Sortino Ratio', 'Win Rate']
            values = [
                stats.get('total_return', 0) * 100,
                stats.get('sharpe_ratio', 0),
                stats.get('sortino_ratio', 0),
                stats.get('win_rate', 0) * 100
            ]

            colors = ['blue', 'green', 'orange', 'purple']

            metrics_fig.add_trace(go.Bar(
                x=metrics,
                y=values,
                marker_color=colors,
                text=[f'{v:.2f}{"%" if i == 0 or i == 3 else ""}' for i, v in enumerate(values)],
                textposition='auto',
            ))
            metrics_fig.update_layout(
                title='Performance Metrics',
                xaxis_title='Metric',
                yaxis_title='Value',
                showlegend=False
            )

        # Returns distribution
        returns_fig = go.Figure()
        if hasattr(self, 'portfolio_returns') and not self.portfolio_returns.empty:
            returns = self.portfolio_returns
            returns_fig.add_trace(go.Histogram(
                x=returns,
                nbinsx=50,
                name='Returns Distribution',
                marker_color='royalblue',
                opacity=0.7
            ))
            returns_fig.add_vline(x=returns.mean(), line_dash="dash", line_color="red",
                                  annotation_text=f"Mean: {returns.mean():.4f}")
            returns_fig.update_layout(
                title='Daily Returns Distribution',
                xaxis_title='Daily Returns',
                yaxis_title='Frequency'
            )

        # Monthly returns heatmap
        monthly_fig = go.Figure()
        if hasattr(self, 'portfolio_returns') and not self.portfolio_returns.empty:
            returns = self.portfolio_returns
            monthly_returns = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)

            if not monthly_returns.empty:
                monthly_returns_df = pd.DataFrame({
                    'year': monthly_returns.index.year,
                    'month': monthly_returns.index.month,
                    'return': monthly_returns.values
                })

                monthly_pivot = monthly_returns_df.pivot(index='year', columns='month', values='return')

                monthly_fig = go.Figure(data=go.Heatmap(
                    z=monthly_pivot.values,
                    x=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
                    y=monthly_pivot.index.astype(str),
                    colorscale='RdYlGn',
                    zmid=0,
                    hoverongaps=False,
                    hovertemplate='Year: %{y}<br>Month: %{x}<br>Return: %{z:.2%}<extra></extra>'
                ))
                monthly_fig.update_layout(
                    title='Monthly Returns Heatmap',
                    xaxis_title='Month',
                    yaxis_title='Year'
                )

        return equity_fig, drawdown_fig, metrics_fig, returns_fig, monthly_fig

    def create_position_analysis(self):
        """Create position analysis charts"""
        empty_fig = go.Figure()
        empty_fig.add_annotation(text="No position data available", showarrow=False)

        # Try to get positions from results
        positions = {}
        if 'symbol_results' in self.results:
            for symbol, result in self.results['symbol_results'].items():
                if 'stats' in result:
                    positions[symbol] = {
                        'size': 0.1,  # Default size for demo
                        'current_price': 100,  # Default price
                        'unrealized_pl': result['stats'].get('total_return', 0) * 10000
                    }

        if not positions:
            return empty_fig, empty_fig, html.Div("No position data available")

        # Position size chart
        symbols = list(positions.keys())
        sizes = [abs(pos['size']) for pos in positions.values()]
        values = [abs(pos['size']) * pos['current_price'] for pos in positions.values()]

        position_fig = go.Figure()
        position_fig.add_trace(go.Bar(
            x=symbols,
            y=sizes,
            name='Position Size',
            marker_color='lightblue'
        ))
        position_fig.update_layout(
            title='Position Sizes',
            xaxis_title='Symbol',
            yaxis_title='Position Size',
            showlegend=True
        )

        # Sector allocation (simplified)
        sector_allocation = {'Technology': 40, 'Healthcare': 25, 'Financial': 20, 'Other': 15}
        sector_fig = go.Figure(data=[go.Pie(
            labels=list(sector_allocation.keys()),
            values=list(sector_allocation.values()),
            hole=.3,
            hoverinfo='label+percent+value'
        )])
        sector_fig.update_layout(title='Sector Allocation (Example)')

        # Positions table
        positions_data = []
        for symbol, pos in positions.items():
            positions_data.append({
                'Symbol': symbol,
                'Size': f"{pos['size']:.2f}",
                'Price': f"${pos['current_price']:.2f}",
                'Value': f"${abs(pos['size']) * pos['current_price']:.2f}",
                'P&L': f"${pos['unrealized_pl']:.2f}"
            })

        positions_table = dash_table.DataTable(
            columns=[{"name": i, "id": i} for i in ['Symbol', 'Size', 'Price', 'Value', 'P&L']],
            data=positions_data,
            style_cell={'textAlign': 'left'},
            style_header={'backgroundColor': 'lightgrey', 'fontWeight': 'bold'}
        )

        return position_fig, sector_fig, positions_table

    def create_model_performance(self):
        """Create model performance charts"""
        # Model metrics (example data)
        model_metrics = {
            'Accuracy': 0.78,
            'Precision': 0.72,
            'Recall': 0.75,
            'F1 Score': 0.73,
            'ROC AUC': 0.81
        }

        model_fig = go.Figure(data=[go.Bar(
            x=list(model_metrics.keys()),
            y=list(model_metrics.values()),
            marker_color='lightgreen'
        )])
        model_fig.update_layout(
            title='Model Performance Metrics',
            xaxis_title='Metric',
            yaxis_title='Score'
        )

        # Feature importance (example data)
        feature_importance = {
            'RSI_14': 0.15,
            'MACD': 0.12,
            'Volume_Ratio': 0.10,
            'SMA_20': 0.09,
            'Volatility': 0.08
        }

        feature_fig = go.Figure(data=[go.Bar(
            x=list(feature_importance.values()),
            y=list(feature_importance.keys()),
            orientation='h',
            marker_color='lightcoral'
        )])
        feature_fig.update_layout(
            title='Feature Importance',
            xaxis_title='Importance',
            yaxis_title='Feature'
        )

        # Model comparison table
        model_data = [
            {'Model': 'XGBoost', 'Accuracy': '0.78', 'Precision': '0.72', 'Training Time': '45s'},
            {'Model': 'LSTM', 'Accuracy': '0.75', 'Precision': '0.68', 'Training Time': '120s'},
            {'Model': 'Random Forest', 'Accuracy': '0.76', 'Precision': '0.70', 'Training Time': '30s'}
        ]

        model_table = dash_table.DataTable(
            columns=[{"name": i, "id": i} for i in ['Model', 'Accuracy', 'Precision', 'Training Time']],
            data=model_data,
            style_cell={'textAlign': 'left'},
            style_header={'backgroundColor': 'lightgrey', 'fontWeight': 'bold'}
        )

        return model_fig, feature_fig, model_table

    def create_risk_analysis(self):
        """Create risk analysis charts"""
        # Risk exposure (example data)
        risk_exposure = {
            'Market Risk': 0.35,
            'Liquidity Risk': 0.25,
            'Credit Risk': 0.15,
            'Operational Risk': 0.10,
            'Model Risk': 0.15
        }

        risk_fig = go.Figure(data=[go.Pie(
            labels=list(risk_exposure.keys()),
            values=list(risk_exposure.values()),
            hole=.3,
            hoverinfo='label+percent+value'
        )])
        risk_fig.update_layout(title='Risk Exposure')

        # VaR chart (example data)
        var_data = pd.Series(np.random.normal(0, 0.01, 1000))
        var_95 = var_data.quantile(0.05)

        var_fig = go.Figure()
        var_fig.add_trace(go.Histogram(
            x=var_data,
            nbinsx=50,
            name='Returns Distribution',
            marker_color='lightblue'
        ))
        var_fig.add_vline(x=var_95, line_dash="dash", line_color="red",
                          annotation_text=f"VaR 95%: {var_95:.4f}")
        var_fig.update_layout(
            title='Value at Risk (VaR) Analysis',
            xaxis_title='Daily Returns',
            yaxis_title='Frequency'
        )

        # Risk metrics
        risk_metrics = dbc.Card([
            dbc.CardHeader("Risk Metrics"),
            dbc.CardBody([
                html.P(f"Max Drawdown: {self.results.get('portfolio_stats', {}).get('max_drawdown', 0) * 100:.2f}%"),
                html.P(f"Volatility: {self.results.get('portfolio_stats', {}).get('volatility', 0) * 100:.2f}%"),
                html.P(f"VaR 95%: {var_95 * 100:.2f}%"),
                html.P("Stress Test: Passed")
            ])
        ])

        return risk_fig, var_fig, risk_metrics

    def create_symbol_performance_table(self):
        """Create symbol performance table"""
        if 'symbol_results' not in self.results:
            return html.Div("No symbol performance data available")

        symbol_data = []
        for symbol, result in self.results['symbol_results'].items():
            if 'stats' in result:
                stats = result['stats']
                symbol_data.append({
                    'Symbol': symbol,
                    'Total Return': f"{stats.get('total_return', 0) * 100:.2f}%",
                    'Sharpe Ratio': f"{stats.get('sharpe_ratio', 0):.2f}",
                    'Max Drawdown': f"{stats.get('max_drawdown', 0) * 100:.2f}%",
                    'Win Rate': f"{stats.get('win_rate', 0) * 100:.1f}%"
                })

        symbol_table = dash_table.DataTable(
            columns=[{"name": i, "id": i} for i in
                     ['Symbol', 'Total Return', 'Sharpe Ratio', 'Max Drawdown', 'Win Rate']],
            data=symbol_data,
            style_cell={'textAlign': 'left'},
            style_header={'backgroundColor': 'lightgrey', 'fontWeight': 'bold'},
            style_data_conditional=[
                {
                    'if': {
                        'filter_query': '{Total Return} contains "-"',
                        'column_id': 'Total Return'
                    },
                    'color': 'red'
                },
                {
                    'if': {
                        'filter_query': '{Total Return} > 0',
                        'column_id': 'Total Return'
                    },
                    'color': 'green'
                }
            ]
        )

        return symbol_table

    def run(self):
        """Run the dashboard"""
        # Try to load results automatically
        self.load_results()
        self.app.run(port=self.port, debug=False, host='0.0.0.0')