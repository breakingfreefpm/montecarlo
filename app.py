# -*- coding: utf-8 -*-
"""
個人化的蒙地卡羅金融模擬器 (V9.1 - 語法修正版)
作者：Gemini AI
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. 核心計算函數 ---

def get_data_options(data_dir='data'):
    """掃描指定資料夾，找出所有 .csv 檔案並生成選項字典。"""
    options = {}
    if not os.path.isdir(data_dir):
        return options # 如果資料夾不存在，返回空字典
    
    for filename in os.listdir(data_dir):
        if filename.endswith('.csv'):
            # 使用檔名（不含 .csv）作為顯示名稱
            display_name = os.path.splitext(filename)[0]
            options[display_name] = filename
    return options

def load_data(filepath, assets_to_load, inflation_model, fixed_inflation_rate):
    """
    從上傳的檔案中載入每日價格數據，並轉換為月報酬率。
    """
    try:
        df_daily = pd.read_csv(filepath, parse_dates=['Date'], index_col='Date')
        
        for asset in assets_to_load:
            if asset not in df_daily.columns:
                st.error(f"錯誤：資產 '{asset}' 在檔案 '{os.path.basename(filepath)}' 中找不到。")
                return None

        asset_prices = df_daily[assets_to_load]
        daily_returns = asset_prices.pct_change(fill_method=None)
        monthly_asset_returns = daily_returns.resample('ME').apply(lambda x: (1 + x).prod() - 1)
        
        if inflation_model == 'Historical Inflation':
            if 'INFLATION' not in df_daily.columns:
                st.error("錯誤：使用歷史通膨時，CSV檔案中必須包含 'INFLATION' (CPI指數) 欄位。")
                return None
            inflation_cpi = df_daily['INFLATION'].dropna()
            monthly_cpi = inflation_cpi.resample('ME').last()
            monthly_inflation_returns = monthly_cpi.pct_change()
        
        elif inflation_model == 'Fixed Rate':
            monthly_inflation_rate = (1 + fixed_inflation_rate)**(1/12) - 1
            monthly_inflation_returns = pd.Series(monthly_inflation_rate, index=monthly_asset_returns.index)

        monthly_returns_df = monthly_asset_returns
        monthly_returns_df['INFLATION'] = monthly_inflation_returns
        monthly_returns_df = monthly_returns_df.dropna()
        
        st.sidebar.success(f"數據 '{os.path.basename(filepath)}' 載入成功！")
        return monthly_returns_df

    except Exception as e:
        st.error(f"處理數據時發生錯誤：{e}")
        return None

def get_bootstrap_samples(df, model, block_size, num_months):
    """根據選擇的 Bootstrap 模型產生抽樣序列"""
    if 'Year' not in df.columns: df['Year'] = df.index.year
    years = df['Year'].unique()
    
    if model == 'Single Month':
        sampled_indices = np.random.choice(df.index, size=num_months, replace=True); return df.loc[sampled_indices].copy()

    if model == 'Single Year':
        num_years_to_sample = -(-num_months // 12); sampled_years = np.random.choice(years, size=num_years_to_sample, replace=True)
        sampled_df = pd.concat([df[df['Year'] == year] for year in sampled_years]); return sampled_df.iloc[:num_months].copy()

    if model == 'Block of Years':
        num_blocks_to_sample = -(-num_months // (12 * block_size)); possible_starts = years[:-block_size + 1] if block_size > 1 else years
        if len(possible_starts) == 0: raise ValueError(f"區塊大小 {block_size} 大於總年數，無法抽樣。")
        sampled_start_years = np.random.choice(possible_starts, size=num_blocks_to_sample, replace=True); sampled_df = pd.DataFrame()
        for start_year in sampled_start_years:
            block_years = range(start_year, start_year + block_size); block_df = df[df['Year'].isin(block_years)]; sampled_df = pd.concat([sampled_df, block_df])
        return sampled_df.iloc[:num_months].copy()
        
    return pd.DataFrame()

def run_single_simulation(df_path, assets, weights, initial_amount, cashflow_mode, cashflow_amount, cashflow_freq, is_inflation_adj, rebal_freq):
    """執行單次模擬並返回包含所有指標的字典"""
    portfolio_history = [initial_amount]; portfolio_ex_cashflow_history = [initial_amount]; asset_values = {asset: initial_amount * weight for asset, weight in zip(assets, weights)}
    path_monthly_returns, path_monthly_inflation = [], []; current_cashflow_amount = cashflow_amount
    if cashflow_mode == 'withdraw_fixed_percentage': current_cashflow_amount = cashflow_amount / 100.0
    
    num_months = df_path.shape[0]
    for month in range(num_months):
        total_value_before_growth = sum(asset_values.values())
        if total_value_before_growth <= 0:
            remaining_months = num_months - month; portfolio_history.extend([0] * remaining_months); portfolio_ex_cashflow_history.extend([portfolio_ex_cashflow_history[-1]] * remaining_months)
            path_monthly_returns.extend([-1] * remaining_months); path_monthly_inflation.extend([path_monthly_inflation[-1] if path_monthly_inflation else 0] * remaining_months)
            break
        
        weighted_return = 0
        if total_value_before_growth > 0:
            for asset in assets:
                proportion = asset_values[asset] / total_value_before_growth
                weighted_return += proportion * df_path[asset].iloc[month]
        
        path_monthly_returns.append(weighted_return); path_monthly_inflation.append(df_path['INFLATION'].iloc[month])
        portfolio_ex_cashflow_history.append(portfolio_ex_cashflow_history[-1] * (1 + weighted_return))
        for asset in assets: asset_values[asset] *= (1 + df_path[asset].iloc[month])
        
        is_cashflow_month = (cashflow_freq == 'Annually' and (month + 1) % 12 == 0) or (cashflow_freq == 'Monthly')
        if cashflow_mode != 'none' and is_cashflow_month:
            total_value_before_cashflow = sum(asset_values.values()); cashflow_this_period = 0
            if cashflow_mode == 'contribute_fixed': cashflow_this_period = -current_cashflow_amount
            elif cashflow_mode == 'withdraw_fixed_amount': cashflow_this_period = current_cashflow_amount
            elif cashflow_mode == 'withdraw_fixed_percentage':
                annual_rate = current_cashflow_amount; monthly_rate = annual_rate / 12.0
                period_rate = annual_rate if cashflow_freq == 'Annually' else monthly_rate; cashflow_this_period = total_value_before_cashflow * period_rate
            if total_value_before_cashflow > 0:
                for asset in assets:
                    proportion = asset_values[asset] / total_value_before_cashflow
                    asset_values[asset] -= cashflow_this_period * proportion
            if is_inflation_adj and (cashflow_mode in ['contribute_fixed', 'withdraw_fixed_amount']):
                if month < len(df_path):
                    inflation_rate = df_path['INFLATION'].iloc[month]
                    current_cashflow_amount *= (1 + inflation_rate)

        is_rebalancing_month = (rebal_freq == 'Rebalance annually' and (month + 1) % 12 == 0) or (rebal_freq == 'Rebalance semi-annually' and (month + 1) % 6 == 0)
        if is_rebalancing_month and sum(asset_values.values()) > 0:
            total_portfolio_value = sum(asset_values.values())
            for asset, weight in zip(assets, weights): asset_values[asset] = total_portfolio_value * weight
        
        portfolio_history.append(sum(asset_values.values()))
        
    portfolio_history = np.array(portfolio_history); portfolio_ex_cashflow_history = np.array(portfolio_ex_cashflow_history)
    path_monthly_returns = np.array(path_monthly_returns); path_monthly_inflation = np.array(path_monthly_inflation)
    
    years = len(path_monthly_returns) / 12.0
    nominal_cagr = (portfolio_history[-1] / portfolio_history[0])**(1/years) - 1 if portfolio_history[0] > 0 and portfolio_history[-1] > 0 else -1
    inflation_cagr = (1 + path_monthly_inflation).prod()**(1/years) - 1 if path_monthly_inflation.size > 0 else 0
    real_cagr = (1 + nominal_cagr) / (1 + inflation_cagr) - 1
    
    nominal_end_balance = portfolio_history[-1]
    cumulative_inflation = (1 + path_monthly_inflation).prod() if path_monthly_inflation.size > 0 else 1
    real_end_balance = nominal_end_balance / cumulative_inflation
    
    annual_returns = [(1 + path_monthly_returns[i:i+12]).prod() - 1 for i in range(0, len(path_monthly_returns), 12)]
    annual_mean_return = np.mean(annual_returns) if annual_returns else 0
    annualized_volatility = np.std(path_monthly_returns) * np.sqrt(12)
    
    peak = np.maximum.accumulate(portfolio_history)
    max_drawdown = np.min((portfolio_history - peak) / peak) if np.any(peak > 0) else 0
    
    peak_ex_cashflow = np.maximum.accumulate(portfolio_ex_cashflow_history)
    max_drawdown_ex_cashflows = np.min((portfolio_ex_cashflow_history - peak_ex_cashflow) / peak_ex_cashflow) if np.any(peak_ex_cashflow > 0) else 0
    
    return {
        "nominal_cagr": nominal_cagr, "real_cagr": real_cagr,
        "nominal_end_balance": nominal_end_balance, "real_end_balance": real_end_balance,
        "annual_mean_return": annual_mean_return, "annualized_volatility": annualized_volatility,
        "max_drawdown": max_drawdown, "max_drawdown_ex_cashflows": max_drawdown_ex_cashflows,
        "monthly_returns": path_monthly_returns, "portfolio_history": portfolio_history
    }

def analyze_results(all_simulations_data, num_simulations, risk_free_rate):
    """分析所有模擬結果並返回 DataFrame 和圖表數據"""
    metrics = {
        "Time Weighted Rate of Return (nominal)": [s['nominal_cagr'] for s in all_simulations_data],
        "Time Weighted Rate of Return (real)": [s['real_cagr'] for s in all_simulations_data],
        "Portfolio End Balance (nominal)": [s['nominal_end_balance'] for s in all_simulations_data],
        "Portfolio End Balance (real)": [s['real_end_balance'] for s in all_simulations_data],
        "Annual Mean Return (nominal)": [s['annual_mean_return'] for s in all_simulations_data],
        "Annualized Volatility": [s['annualized_volatility'] for s in all_simulations_data],
    }
    sharpe_ratios, sortino_ratios = [], []
    for s in all_simulations_data:
        cagr, volatility, monthly_returns = s['nominal_cagr'], s['annualized_volatility'], s['monthly_returns']
        sharpe = (cagr - risk_free_rate) / volatility if volatility > 0 else 0
        sharpe_ratios.append(sharpe)
        negative_returns = monthly_returns[monthly_returns < 0]
        downside_deviation = np.std(negative_returns) * np.sqrt(12) if len(negative_returns) > 0 else 0
        sortino = (cagr - risk_free_rate) / downside_deviation if downside_deviation > 0 else 0
        sortino_ratios.append(sortino)
    metrics["Sharpe Ratio"], metrics["Sortino Ratio"] = sharpe_ratios, sortino_ratios
    metrics["Maximum Drawdown"], metrics["Maximum Drawdown Excluding Cashflows"] = [s['max_drawdown'] for s in all_simulations_data], [s['max_drawdown_ex_cashflows'] for s in all_simulations_data]
    metrics["Perpetual Withdrawal Rate"] = metrics["Time Weighted Rate of Return (real)"]
    
    percentiles_to_calc = [10, 25, 50, 75, 90]
    summary_dict = {}
    for name, data in metrics.items():
        percentile_values = [np.percentile(data, p) for p in percentiles_to_calc]
        summary_dict[name] = percentile_values
    
    summary_df = pd.DataFrame.from_dict(summary_dict, orient='index', columns=[f'{p}th Percentile' for p in percentiles_to_calc])
    
    final_values = metrics["Portfolio End Balance (nominal)"]
    survival_rate = (np.array(final_values) > 1).mean() * 100
    survival_text = f"{len(final_values)} portfolios out of {num_simulations} simulated portfolios ({survival_rate:.2f}%) survived all withdrawals."
    
    all_paths = [s['portfolio_history'] for s in all_simulations_data]
    max_len = max(len(p) for p in all_paths) if all_paths else 0
    all_paths_padded = [np.pad(p, (0, max_len - len(p)), 'constant', constant_values=p[-1]) for p in all_paths]
    all_paths_np = np.array(all_paths_padded)
    
    return summary_df, survival_text, all_paths_np


# --- 2. Streamlit 網頁介面 ---
st.set_page_config(layout="wide", page_title="蒙地卡羅金融模擬器")
st.title('📈 個人化蒙地卡羅金融模擬器')

st.sidebar.header('使用者設定')

DATA_OPTIONS = get_data_options()

if not DATA_OPTIONS:
    st.error("錯誤：在 'data' 資料夾中找不到任何 .csv 檔案。請先新增數據檔案。")
    st.stop()

selected_display_name = st.sidebar.selectbox("1. 選擇主要歷史數據", options=list(DATA_OPTIONS.keys()))
selected_filename = DATA_OPTIONS[selected_display_name]

st.sidebar.subheader('2. 投資組合設定')
asset1_name = st.sidebar.text_input('資產1名稱 (需與CSV欄位名對應)', value=selected_display_name)
asset1_alloc = st.sidebar.slider(f'{asset1_name} 比例', 0.0, 1.0, 0.6, 0.05)
asset2_name = st.sidebar.text_input('資產2名稱 (需與CSV欄位名對應)', value='CASH')
st.sidebar.write(f"{asset2_name} 比例: {1.0 - asset1_alloc:.2%}")
PORTFOLIO_ALLOCATION = {asset1_name: asset1_alloc, asset2_name: 1.0 - asset1_alloc}
RISK_FREE_ASSET = st.sidebar.text_input('無風險資產名稱 (用於計算Sharpe Ratio)', value='CASH')
REBALANCING_FREQUENCY = st.sidebar.selectbox('再平衡頻率', ['Rebalance annually', 'Rebalance semi-annually', 'No rebalancing'])
st.sidebar.subheader('3. 核心財務設定')
INITIAL_AMOUNT = st.sidebar.number_input('初始金額', min_value=1, value=1_000_000, step=10000)
SIMULATION_PERIOD_YEARS = st.sidebar.slider('模擬總年期 (年)', 1, 70, 30, 1)
st.sidebar.subheader('4. 現金流設定')
CASHFLOW_MODE = st.sidebar.selectbox('現金流模式', ['withdraw_fixed_amount', 'withdraw_fixed_percentage', 'contribute_fixed', 'none'])
CASHFLOW_AMOUNT = st.sidebar.number_input('金額 / 百分比', min_value=0, value=40000, step=1000)
CASHFLOW_FREQUENCY = st.sidebar.selectbox('提款/投入頻率', ['Annually', 'Monthly'])
IS_INFLATION_ADJUSTED = st.sidebar.checkbox('固定金額現金流根據通膨調整', value=True)
st.sidebar.subheader('5. 模擬模型設定')
BOOTSTRAP_MODEL = st.sidebar.selectbox('Bootstrap 模型', ['Single Year', 'Single Month', 'Block of Years'])
BLOCK_OF_YEARS_SIZE = st.sidebar.slider('區塊大小 (年)', 2, 10, 3, 1) if BOOTSTRAP_MODEL == 'Block of Years' else 3
SEQUENCE_OF_RETURNS_RISK = st.sidebar.selectbox('序列回報風險', ['No Adjustments', 'Worst 1 Year First', 'Worst 2 Years First', 'Worst 3 Years First'])
st.sidebar.subheader('6. 通膨設定')
INFLATION_MODEL = st.sidebar.selectbox('通膨模型', ['Historical Inflation', 'Fixed Rate'])
FIXED_INFLATION_RATE = st.sidebar.slider('固定年化通膨率', 0.0, 0.1, 0.02, 0.005) if INFLATION_MODEL == 'Fixed Rate' else 0.0
NUM_SIMULATIONS = st.sidebar.select_slider('模擬次數', options=[100, 500, 1000, 5000, 10000], value=1000)

run_button = st.sidebar.button('🚀 開始執行模擬')

# --- 3. 主畫面顯示與執行邏輯 ---
if run_button:
    file_path = os.path.join('data', selected_filename)
    
    if os.path.exists(file_path):
        with st.spinner('模擬進行中... 這可能需要數分鐘，請稍候...'):
            assets_in_portfolio = list(PORTFOLIO_ALLOCATION.keys())
            assets_to_load = assets_in_portfolio.copy()
            if RISK_FREE_ASSET not in assets_to_load: assets_to_load.append(RISK_FREE_ASSET)
            
            hist_monthly_returns = load_data(file_path, assets_to_load, INFLATION_MODEL, FIXED_INFLATION_RATE)

            if hist_monthly_returns is not None and not hist_monthly_returns.empty:
                risk_free_rate_monthly = hist_monthly_returns[RISK_FREE_ASSET].mean()
                risk_free_rate_annual = (1 + risk_free_rate_monthly)**12 - 1
                
                num_months_total = SIMULATION_PERIOD_YEARS * 12
                worst_years_df = pd.DataFrame()
                
                if SEQUENCE_OF_RETURNS_RISK != 'No Adjustments':
                    if 'Year' not in hist_monthly_returns.columns: hist_monthly_returns['Year'] = hist_monthly_returns.index.year
                    main_asset = assets_in_portfolio[0]
                    yearly_returns = hist_monthly_returns.groupby('Year')[main_asset].apply(lambda x: (1 + x).prod() - 1)
                    num_worst_years = int(SEQUENCE_OF_RETURNS_RISK.split(' ')[1])
                    worst_years_list = yearly_returns.nsmallest(num_worst_years).index.tolist()
                    worst_years_df = pd.concat([hist_monthly_returns[hist_monthly_returns['Year'] == year] for year in worst_years_list])

                all_simulation_results = []
                progress_bar = st.progress(0, text="模擬進度")
                for i in range(NUM_SIMULATIONS):
                    num_bootstrap_months = num_months_total - len(worst_years_df)
                    if num_bootstrap_months > 0:
                        bootstrap_path = get_bootstrap_samples(hist_monthly_returns, BOOTSTRAP_MODEL, BLOCK_OF_YEARS_SIZE, num_bootstrap_months)
                        simulation_path_df = pd.concat([worst_years_df, bootstrap_path])
                    else:
                        simulation_path_df = worst_years_df.iloc[:num_months_total]

                    path_result_dict = run_single_simulation(simulation_path_df, assets_in_portfolio, list(PORTFOLIO_ALLOCATION.values()), INITIAL_AMOUNT, CASHFLOW_MODE, CASHFLOW_AMOUNT, CASHFLOW_FREQUENCY, IS_INFLATION_ADJUSTED, REBALANCING_FREQUENCY)
                    all_simulation_results.append(path_result_dict)
                    progress_bar.progress((i + 1) / NUM_SIMULATIONS, text=f"模擬進度: {i+1}/{NUM_SIMULATIONS}")
                
                summary_df, survival_text, all_paths_np = analyze_results(all_simulation_results, NUM_SIMULATIONS, risk_free_rate_annual)
                
                st.subheader('績效摘要 (Performance Summary)')
                
                styler = summary_df.style
                styler.format("{:,.2f}")
                styler.format("{:.2%}", subset=pd.IndexSlice[summary_df.index.str.contains('Rate|Return|Volatility|Drawdown', case=False, na=False), :])
                styler.format("${:,.0f}", subset=pd.IndexSlice[summary_df.index.str.contains('Balance', case=False, na=False), :])
                st.dataframe(styler)

                st.text(survival_text)
                
                st.subheader('投資組合價值分佈圖')
                fig, ax = plt.subplots(figsize=(12, 8))
                if all_paths_np.size > 0:
                    time_points = range(all_paths_np.shape[1])
                    p10, p25, p50, p75, p90 = np.percentile(all_paths_np, [10, 25, 50, 75, 90], axis=0)
                    
                    ax.fill_between(time_points, p10, p90, color='red', alpha=0.3, label='10th-90th Percentile')
                    ax.fill_between(time_points, p25, p75, color='orange', alpha=0.5, label='25th-75th Percentile')
                    ax.plot(time_points, p50, color='blue', label='50th Percentile (Median)')
                    
                    ax.set_title('蒙地卡羅模擬結果'); ax.set_xlabel('月'); ax.set_ylabel('投資組合價值 ($)')
                    ax.grid(True); ax.legend()
                    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
                    st.pyplot(fig)
    else:
        st.error(f"找不到名為 '{selected_filename}' 的數據檔案，請確認您的 'data' 資料夾中包含此檔案。")
else:
    if DATA_OPTIONS:
        st.info('請在左側側邊欄設定所有參數，選擇一個歷史數據，然後點擊 "開始執行模擬"。')
    else:
        st.warning("應用程式已準備就緒，但您尚未在 'data' 資料夾中提供任何 .csv 數據檔案。")