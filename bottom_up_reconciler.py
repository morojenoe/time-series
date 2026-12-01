class BottomUpReconciler:
    """Bottom-up reconciliation для полной существующей ветви hierarchy forecast."""

    def __init__(self, forecast_country, forecast_category):
        self.forecast_country = str(forecast_country)
        self.forecast_category = str(forecast_category)

    def reconcile(self, base_forecasts):
        reconciled = base_forecasts.copy()
        reconciled["ForecastQuantity"] = reconciled["ForecastQuantity"].astype(float)

        group_columns = ["Model", "ForecastStep", "ForecastDate"]

        # Листовые прогнозы товаров остаются неизменными.
        product_mask = (
            reconciled["Level"].eq("Страна × категория × товар")
            & reconciled["Country"].astype("string").eq(self.forecast_country)
            & reconciled["ProductCategory"].astype("string").eq(self.forecast_category)
        )

        # Категория = сумма всех ее товаров в выбранной стране.
        category_mask = (
            reconciled["Level"].eq("Страна × категория")
            & reconciled["Country"].astype("string").eq(self.forecast_country)
            & reconciled["ProductCategory"].astype("string").eq(self.forecast_category)
        )
        product_totals = (
            reconciled.loc[product_mask]
            .groupby(group_columns, as_index=False, sort=False)["ForecastQuantity"]
            .sum()
            .rename(columns={"ForecastQuantity": "ReconciledQuantity"})
        )
        reconciled = reconciled.merge(
            product_totals,
            on=group_columns,
            how="left",
            validate="many_to_one",
        )
        reconciled.loc[category_mask, "ForecastQuantity"] = reconciled.loc[
            category_mask, "ReconciledQuantity"
        ]
        reconciled = reconciled.drop(columns=["ReconciledQuantity"])

        # Страна = сумма всех прогнозов категорий этой страны.
        country_mask = reconciled["Level"].eq("Страна") & reconciled["Country"].astype(
            "string"
        ).eq(self.forecast_country)
        category_totals = (
            reconciled.loc[
                reconciled["Level"].eq("Страна × категория")
                & reconciled["Country"].astype("string").eq(self.forecast_country)
            ]
            .groupby(group_columns, as_index=False, sort=False)["ForecastQuantity"]
            .sum()
            .rename(columns={"ForecastQuantity": "ReconciledQuantity"})
        )
        reconciled = reconciled.merge(
            category_totals,
            on=group_columns,
            how="left",
            validate="many_to_one",
        )
        reconciled.loc[country_mask, "ForecastQuantity"] = reconciled.loc[
            country_mask, "ReconciledQuantity"
        ]
        reconciled = reconciled.drop(columns=["ReconciledQuantity"])

        # Общий итог = сумма прогнозов всех стран.
        total_mask = reconciled["Level"].eq("Итого")
        country_totals = (
            reconciled.loc[reconciled["Level"].eq("Страна")]
            .groupby(group_columns, as_index=False, sort=False)["ForecastQuantity"]
            .sum()
            .rename(columns={"ForecastQuantity": "ReconciledQuantity"})
        )
        reconciled = reconciled.merge(
            country_totals,
            on=group_columns,
            how="left",
            validate="many_to_one",
        )
        reconciled.loc[total_mask, "ForecastQuantity"] = reconciled.loc[
            total_mask, "ReconciledQuantity"
        ]
        reconciled = reconciled.drop(columns=["ReconciledQuantity"])
        forecast_columns = [
            "NodeID",
            "Level",
            "Country",
            "ProductCategory",
            "StockCode",
            "Model",
            "ForecastOrigin",
            "ForecastStep",
            "ForecastDate",
            "ForecastQuantity",
        ]

        reconciled = (
            reconciled[forecast_columns]
            .sort_values(["Model", "NodeID", "ForecastStep"])
            .reset_index(drop=True)
        )
        return reconciled
