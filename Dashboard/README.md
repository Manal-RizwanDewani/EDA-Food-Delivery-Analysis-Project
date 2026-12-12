# Food Delivery Intelligence Dashboard

This Streamlit dashboard reads `food_delivery_dataset - food_delivery_dataset.csv` automatically from the project folder. It does not ask for a CSV upload. The **AI-powered explanation** page has separate question and explanation panels, grounded in the notebook, the dataset schema, KPIs, relevant rows, and calculated group summaries.

## Set up on Windows

For the simplest start, double-click `start_dashboard.bat` in the `Dashboard` folder. It creates the virtual environment if needed, installs the requirements, starts Streamlit, and opens the browser.

You can also open PowerShell in the `Dashboard` folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\run_dashboard.ps1
```

The bypass applies only to those PowerShell processes; it does not change the machine's execution policy.

The setup script creates the project virtual environment at `Dashboard/.venv` and installs the packages from the root `requirement.txt` file. The dashboard runs at `http://localhost:8502`.

## AI configuration

The dashboard reads `Dashboard/.env` automatically. Keep the API key in that file and do not share or commit it. Supported settings are:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

If no key is present or the AI service cannot connect, the answer panel uses relevant notebook findings and calculated dataset summaries instead of showing a raw error. `Dashboard/.env.example` shows the setting names without a real key.

## Dashboard sections

- **Overview:** order, delivery-time, distance, and rating KPIs with hourly demand, delivery-time distribution, and traffic comparisons.
- **Delivery insights:** comparisons by traffic, weather, number of simultaneous deliveries, distance, and vehicle condition.
- **Demand patterns:** hourly, weekday, daily, and monthly order trends.
- **Data quality:** missing values, duplicates, column types, and sample records.
- **Delivery estimate:** sidebar controls for distance, delivery partner rating, city, weather, traffic, vehicle, order type, batch size, and order hour. The main panel compares the scenario with similar historical orders.
- **AI-powered explanation:** separate input and output panels for questions about columns, rows, KPIs, notebook findings, business questions, recommendations, and charts.

Filters are shared across the analytics sections. The data-quality page always reports source-wide quality counts. Order value is not a column in the supplied CSV, so the delivery estimate does not ask for it or use it.
