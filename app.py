import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# 加载训练好的模型和特征列
model = joblib.load('rent_model.joblib')
feature_cols = joblib.load('feature_columns.joblib')


def get_house_input():
  print('\n--- 请输入房屋基本信息 (印度租房市场数据) ---')
  bhk = int(input('1. 卧室数量 (BHK, 例如 1, 2, 3): '))
  size = float(input('2. 房屋面积 (Size, 平方英尺 sq.ft, 例如 1000): '))
  bathroom = int(input('3. 卫生间数量 (Bathroom, 例如 1, 2): '))
  curr_floor = int(input('4. 所在楼层 (Current Floor, 地面层填 0, 地下填 -1): '))
  total_floors = int(input('5. 总楼层数 (Total Floors, 例如 5): '))

  print(
      '6. 城市可选: Kolkata / Mumbai / Bangalore / Delhi / Chennai / Hyderabad'
  )
  city = input('   请输入城市 (City): ').strip()

  locality = input(
      '7. 请输入具体商圈/地段 (Area Locality, 例如 Bandra West / Koramangala /'
      ' Bandel): '
  ).strip()

  print('8. 面积类型可选: Super Area / Carpet Area / Built Area')
  area_type = input('   请输入面积类型 (Area Type): ').strip()

  print('9. 装修情况可选: Unfurnished / Semi-Furnished / Furnished')
  furnishing = input('   请输入装修情况 (Furnishing Status): ').strip()

  print('10. 租客偏好可选: Bachelors/Family / Bachelors / Family')
  tenant = input('    请输入租客偏好 (Tenant Preferred): ').strip()

  print('11. 联系对象可选: Contact Owner / Contact Agent / Contact Builder')
  contact = input('    请输入联系对象 (Point of Contact): ').strip()

  size_per_bhk = size / max(bhk, 1)
  floor_ratio = curr_floor / max(total_floors, 1)

  data = pd.DataFrame(
      [[
          bhk,
          size,
          bathroom,
          curr_floor,
          total_floors,
          size_per_bhk,
          floor_ratio,
          city,
          locality,
          area_type,
          furnishing,
          tenant,
          contact,
      ]],
      columns=feature_cols,
  )
  return data


def predict_real_rent(input_df):
  log_pred = model.predict(input_df)[0]
  return float(np.expm1(log_pred))


def feature_1_predict_rent():
  print('\n========================================')
  print('   [功能 1] 房屋合理月租金智能预测')
  print('========================================')
  input_df = get_house_input()
  pred_rent = predict_real_rent(input_df)
  print(f'\n>>> 模型预测标准月租金: ₹{pred_rent:,.2f} (INR/月)')
  print(f'>>> 建议合理市场区间: ₹{pred_rent*0.95:,.2f} ~ ₹{pred_rent*1.05:,.2f}')


def feature_2_evaluate_quote():
  print('\n========================================')
  print('   [功能 2] 房东报价性价比评估 (高估/低估)')
  print('========================================')
  input_df = get_house_input()
  asking_price = float(
      input('\n请输入房东实际报价 (INR/月, 例如 25000): ')
  )
  pred_rent = predict_real_rent(input_df)

  diff = asking_price - pred_rent
  diff_pct = (diff / pred_rent) * 100

  print('\n--- 租金性价比评估报告 ---')
  print(f'AI 预测市场公允价 : ₹{pred_rent:,.2f} / 月')
  print(f'房东实际报价      : ₹{asking_price:,.2f} / 月')
  print(f'价差与溢价率      : {diff:+,.2f} INR ({diff_pct:+.2f}%)')

  if diff_pct > 15:
    print('>>> 评估结论: [明显高估] 报价远高于同类房源，建议大幅砍价或另寻房源。')
  elif diff_pct > 5:
    print('>>> 评估结论: [略微偏高] 存在一定溢价空间，可尝试议价 5%~10%。')
  elif diff_pct >= -5:
    print('>>> 评估结论: [价格合理] 报价与市场公允水平基本一致，可放心签约。')
  else:
    print('>>> 评估结论: [高性价比 / 低于市场价] 报价低于预测公允值，建议尽快锁定！')


def feature_3_annual_cost_and_compare():
  print('\n========================================')
  print('   [功能 3] 年度总成本测算与减配省钱对比')
  print('========================================')
  base_df = get_house_input()
  deposit_months = int(
      input('\n请输入押金月数 (印度租房常见 2~6 个月, 例如 3): ')
  )

  base_monthly = predict_real_rent(base_df)
  # 若通过中介成交则产生 1 个月中介费，直租房东则免中介费
  is_agent = 'Agent' in base_df['Point of Contact'].values[0]
  brokerage_fee = base_monthly if is_agent else 0.0
  deposit_amount = base_monthly * deposit_months
  annual_rent = base_monthly * 12
  first_year_cash_out = annual_rent + deposit_amount + brokerage_fee

  print('\n--- 当前方案年度居住成本明细 ---')
  print(f'预测月租金             : ₹{base_monthly:,.2f}')
  print(f'全年 12 个月纯租金     : ₹{annual_rent:,.2f}')
  print(f'一次性押金 ({deposit_months} 个月)     : ₹{deposit_amount:,.2f}')
  print(
      f'中介服务费             : ₹{brokerage_fee:,.2f}'
      f" ({'含1个月中介费' if is_agent else '房东直租免中介费'})"
  )
  print(f'>>> 首年总现金支出预算 : ₹{first_year_cash_out:,.2f}')

  # What-If 对比方案：转为 Unfurnished 毛坯 + Contact Owner 房东直租
  alt_df = base_df.copy()
  alt_df['Furnishing Status'] = 'Unfurnished'
  alt_df['Point of Contact'] = 'Contact Owner'
  alt_monthly = predict_real_rent(alt_df)
  alt_annual_rent = alt_monthly * 12
  saved_annual = (annual_rent + brokerage_fee) - alt_annual_rent

  print('\n--- 智能省钱方案对比 (转为 Unfurnished + 房东直租) ---')
  print(f'优化方案预测月租金     : ₹{alt_monthly:,.2f}')
  print(f'优化方案首年纯支出     : ₹{alt_annual_rent:,.2f} (免中介费)')
  if saved_annual > 0:
    print(f'>>> 预计首年净节省支出 : ₹{saved_annual:,.2f} INR！')
  else:
    print('>>> 当前方案已接近最优性价比配置！')


def main():
  while True:
    print('\n========================================')
    print('   房屋租金智能预测与分析系统 (INR)')
    print('========================================')
    print('1. 合理月租金智能预测')
    print('2. 房东报价性价比评估 (高估/低估判断)')
    print('3. 年度总成本测算与省钱方案对比')
    print('0. 退出程序')
    choice = input('请选择功能编号: ').strip()

    if choice == '1':
      feature_1_predict_rent()
    elif choice == '2':
      feature_2_evaluate_quote()
    elif choice == '3':
      feature_3_annual_cost_and_compare()
    elif choice == '0':
      print('感谢使用，程序已退出！')
      break
    else:
      print('输入无效，请重新输入！')


if __name__ == '__main__':
  main()