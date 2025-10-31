import os, json, uuid, logging
from typing import Optional, Dict, Any
logger = logging.getLogger(__name__)
ORDER_STORE_FILE = os.getenv("ORDER_STORE_FILE", "order_store.json")

def _load_order_store():
    try:
        if os.path.exists(ORDER_STORE_FILE):
            with open(ORDER_STORE_FILE, "r", encoding="utf-8") as fh:
                return json.load(fh)
    except Exception:
        pass
    return {}

def _save_order_store(store: dict):
    try:
        with open(ORDER_STORE_FILE, "w", encoding="utf-8") as fh:
            json.dump(store, fh, indent=2)
    except Exception:
        pass

class MockBroker:
    def __init__(self):
        self.positions = {}
        self.orders = {}

    def place_order(self, symbol: str, qty: float, side: str, order_type: str = "market", price: Optional[float]=None, client_id: Optional[str]=None):
        client_id = client_id or str(uuid.uuid4())
        store = _load_order_store()
        if client_id in store:
            return {"success": True, "order_id": store[client_id], "info": "idempotent"}
        order_id = str(uuid.uuid4())
        store[client_id] = order_id
        _save_order_store(store)
        executed = int(round(qty))
        self.orders[order_id] = {"symbol": symbol, "qty": executed, "side": side, "status": "filled", "filled_qty": executed}
        pos = self.positions.get(symbol, 0)
        if side.lower() in ("buy","long"):
            pos += executed
        else:
            pos -= executed
        self.positions[symbol] = pos
        logger.info(f"MockBroker placed {side} {executed} {symbol} as {order_id}")
        return {"success": True, "order_id": order_id, "filled_qty": executed}

    def get_positions(self):
        return self.positions
