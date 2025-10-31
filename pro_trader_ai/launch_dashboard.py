from monitor import TradingDashboard
if __name__ == "__main__":
    dash = TradingDashboard()
    try:
        dash.render()
    except Exception as e:
        print("Dashboard render error:", e)
        print("You can use TradingDashboard.get_metrics() and get_alerts() programmatically.")