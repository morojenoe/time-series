import pandas as pd


class SeasonalNaiveForecaster:
    def fit(self, sales):
        self.sales = sales["Quantity"]
        errors = (self.sales - self.sales.shift(7)).dropna()
        self.error_quantiles = (
            errors.groupby(errors.index.dayofweek).quantile([0.1, 0.5, 0.9]).unstack()
        )
        if not set(range(7)).issubset(self.error_quantiles.index):
            raise ValueError("Train должен содержать ошибки для каждого дня недели.")
        return self

    def predict(self, horizon):
        series = self.sales
        index = pd.date_range(
            series.index[-1],
            periods=horizon + 1,
            freq=pd.infer_freq(series.index),
        )[1:]
        naive = [series.iloc[-7 + step % 7] for step in range(horizon)]
        errors = self.error_quantiles.reindex(index.dayofweek)
        forecast = errors.add(naive, axis=0).clip(lower=0)
        forecast.index = index
        forecast.columns = [f"P{int(q * 100)}" for q in forecast.columns]
        return forecast
