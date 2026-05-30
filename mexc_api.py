import requests as r

class MexcTaken():

    url = "https://api.mexc.com"

    def __init__(self, symbol, limit=500, interval='5m', timeout=30):
        self.symbol = symbol
        self.limit = limit
        self.interval = interval
        self.timeout = timeout

    def take_a_klines(self, start_time=None, end_time=None):
        params = {
            'symbol': self.symbol,
            'interval': self.interval,
            'limit': self.limit,
        }

        if start_time is not None:
            params['startTime'] = start_time
        if end_time is not None:
            params['endTime'] = end_time

        take = r.get(
            f'{self.url}/api/v3/klines',
            params = params,
            timeout = self.timeout
        )
        take.raise_for_status()
        return take.json()
    def take_trades(self):
        resp = r.get(
            f"{self.url}/api/v3/aggTrades",
            params={
                "symbol": self.symbol,
                "limit": self.limit
            },
            timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json()

    def take_book_ticker(self):
        resp = r.get(
            f"{self.url}/api/v3/ticker/bookTicker",
            params={
                "symbol": self.symbol
            },
            timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json()

    def take_depth(self):
        resp = r.get(
            f"{self.url}/api/v3/depth",
            params={
                "symbol": self.symbol,
                "limit": self.limit
            },
            timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json()