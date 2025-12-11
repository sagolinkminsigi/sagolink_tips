import pandas as pd
import numpy as np
import random
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns

def calculate_metrics_from_json(json_data, actual_settlement_column=None):
    """
    SQL 결과 JSON 데이터를 바탕으로 RMSE, MAE 계산
    예측값과 측정값을 함께 출력
    """
    
    # JSON 데이터를 DataFrame으로 변환
    if isinstance(json_data, str):
        df = pd.read_json(json_data)
    else:
        df = pd.DataFrame(json_data)
    
    print("데이터 샘플:")
    print(df.head())
    print(f"\n데이터 shape: {df.shape}")
    print(f"\n컬럼 목록: {df.columns.tolist()}")
    
    # 기본 분석
    print(f"\n=== 기본 통계 ===")
    print(f"최소 예상 합의금 평균: {df['min_expected_settlement_amount'].mean():,.0f}원")
    print(f"최대 예상 합의금 평균: {df['max_expected_settlement_amount'].mean():,.0f}원")
    print(f"최소-최대 차이 평균: {(df['max_expected_settlement_amount'] - df['min_expected_settlement_amount']).mean():,.0f}원")
    print(f"실제 합의금  평균: {df['actual_settlement_amount'].mean():,.0f}원")
    # 시나리오 1: 최소/최대 예상값 간 비교 (검증용)
    print(f"\n=== 지표 값 ===")
    
    # 중간값 계산 (최소와 최대의 평균)
    df['mid_expected_settlement'] = (df['min_expected_settlement_amount'] + df['max_expected_settlement_amount']) / 2
    
    # 최소값을 중간값에 대한 예측으로 간주하고 평가
    actual_mid = df['mid_expected_settlement']
    predicted_min = df['min_expected_settlement_amount']
    actual_amount = df['actual_settlement_amount']
    
    rmse_min_to_mid = np.sqrt(mean_squared_error(actual_amount, predicted_min))
    mae_min_to_mid = mean_absolute_error(actual_amount, predicted_min)
    
    rmspe_min_to_mid = (rmse_min_to_mid / actual_amount.mean()) 
    mape_min_to_mid = (mae_min_to_mid / actual_amount.mean()) 
    
    print(f"RMSE: {rmse_min_to_mid:,.0f}원 (오차율: {rmspe_min_to_mid:.2f})")
    print(f"MAE: {mae_min_to_mid:,.0f}원 (오차율: {mape_min_to_mid:.2f})")
    
    # 예측값과 측정값 샘플 출력
    print(f"\n[예측값 vs 실제값 샘플 비교]")
    
    sample_size = min(5, len(df))
    for i in range(sample_size):
        print(f"  데이터 {i+1}: 예측값(최소)={predicted_min.iloc[i]:,.0f}원, 실제값={actual_amount.iloc[i]:,.0f}원, 오차={abs(predicted_min.iloc[i]-actual_amount.iloc[i]):,.0f}원")
    

    # 결과 시각화
    visualize_results(df)
    

def visualize_results(df):
    """결과 시각화"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 최소-최대 예상 합의금 분포
    axes[0, 0].hist(df['min_expected_settlement_amount'], bins=30, alpha=0.7, label='최소 예상', color='blue')
    axes[0, 0].hist(df['max_expected_settlement_amount'], bins=30, alpha=0.7, label='최대 예상', color='red')
    axes[0, 0].set_xlabel('exp settlement')
    axes[0, 0].set_ylabel('frequency')
    axes[0, 0].set_title('min/max distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 산점도: 최소 vs 최대 예상값
    axes[0, 1].scatter(df['min_expected_settlement_amount'], df['max_expected_settlement_amount'], alpha=0.6)
    axes[0, 1].plot([df['min_expected_settlement_amount'].min(), df['max_expected_settlement_amount'].max()], 
                    [df['min_expected_settlement_amount'].min(), df['max_expected_settlement_amount'].max()], 
                    'r--', alpha=0.8)
    axes[0, 1].set_xlabel('min exp settlement')
    axes[0, 1].set_ylabel('max exp settlement')
    axes[0, 1].set_title('min vs max exp settlement')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 과실 비율에 따른 예상 합의금
    if 'fault' in df.columns:
        axes[1, 0].scatter(df['fault'], df['min_expected_settlement_amount'], alpha=0.6, label='최소 예상')
        axes[1, 0].scatter(df['fault'], df['max_expected_settlement_amount'], alpha=0.6, label='최대 예상')
        axes[1, 0].set_xlabel('fault ratio')
        axes[1, 0].set_ylabel('exp settlement')
        axes[1, 0].set_title('exp settlement by fault ratio')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 입원일수에 따른 예상 합의금
    if 'inpatient_days' in df.columns:
        axes[1, 1].scatter(df['inpatient_days'], df['min_expected_settlement_amount'], alpha=0.6, label='최소 예상')
        axes[1, 1].scatter(df['inpatient_days'], df['max_expected_settlement_amount'], alpha=0.6, label='최대 예상')
        axes[1, 1].set_xlabel('inpatient_days')
        axes[1, 1].set_ylabel('exp settlement')
        axes[1, 1].set_title('exp settlement by inpatient_days')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# 사용 예시
if __name__ == "__main__":
    with open('./sago_data2.json', 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    
    # 메트릭 계산 실행 (실제 합의금 컬럼 지정)
    metrics = calculate_metrics_from_json(json_data, 'actual_settlement_amount')
