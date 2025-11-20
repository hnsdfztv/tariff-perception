# Problem Description: Problem C
## Impact of U.S. Tariff Policies on Global Trade and Regional Economies

### 1. 背景 (Context)
- **时间设定**: 2025年4月（特朗普政府第二任期）。
- **核心政策**: "互惠关税" (Reciprocal Tariffs)。
  - **基准关税**: 所有贸易伙伴征收 10% 最低基准关税。
  - **附加关税**: 对约60个有贸易逆差的国家/地区（含中国）征收更高关税（11%-50%）。
- **现状数据**: 
  - 美国加权平均关税从 2.44% 飙升至 20.11%（创1933年以来新高）。
  - 中美贸易受挫：政策生效当月，美从华进口同比下降20%，对华出口下降13%。

### 2. 待解决问题 (Tasks)

#### **Q1: 大豆贸易格局重塑 (Global Soybean Trade)**
The United States, Brazil, and Argentina are the world’s largest soybean producers and exporters, while China is the largest soybean importer. Analyze the current state of soybean trade between China and these countries. Develop a model to assess the impact of U.S. tariff adjustments on the soybean industries of the U.S., Brazil, and Argentina. Estimate the post-adjustment distribution of soybean export volumes and values for these three countries.
- **对象**: 美国、巴西、阿根廷（出口国） vs 中国（进口国）。
- **任务**: 
  1. 分析当前大豆贸易现状。
  2. 建立模型评估美国关税调整对三国大豆产业的影响。
  3. 预测调整后的出口量和出口额分布。

#### **Q2: 汽车产业与非关税壁垒 (Automobile Industry Strategy)**
The United States is the world’s second-largest automobile market and the largest automobile importer. In 2024, 46% of cars sold in the U.S. were imported [5], with Japan as a major source. Besides direct exports from Japan, Japanese automakers also invest in U.S. production or manufacture in countries like
 Mexico for export to the U.S. Analyze the current position of Japanese automobiles in the U.S. market. Develop a model that incorporates Japan’s non-tariff response-2 strategies and economic transmission effects to examine the impact of U.S. tariff adjustments on U.S.-Japan automobile trade, the structure of U.S. auto imports, and the U.S. automobile industry.
- **对象**: 美国（第二大市场，最大进口国）、日本（主要来源国）、墨西哥（生产基地）。
- **背景**: 日本车企在美国设厂或通过墨西哥出口以规避关税。
- **任务**: 
  1. 分析日系车在美国市场的地位。
  2. 建立模型，纳入日本的“非关税应对策略”（如FDI）和经济传导效应。
  3. 评估对美日汽车贸易、美国进口结构及美国本土汽车工业的影响。

#### **Q3: 半导体产业：关税 vs 补贴 (Semiconductor War)**
The United States dominates the global semiconductor (chip) industry but lacks strong manufacturing capacity. The Biden administration passed the CHIPS and Science Act in August 2022, using subsidies to boost advanced semiconductor manufacturing. However, the Trump administration in 2025 argued that tariffs are more effective than subsidies. Concurrently, the U.S. imposed export controls on high-end chips to China, citing national security and technological leadership concerns. Develop a model analyzing the effects of U.S. tariff policies on domestic semiconductor manufacturing and trade in high-, mid-, and low-end chips, considering both economic efficiency and national security
- **对象**: 高端、中端、低端芯片。
- **矛盾点**: 拜登《芯片法案》（补贴） vs 特朗普关税政策 + 出口管制（国家安全）。
- **任务**: 
  1. 建立模型分析关税政策对美国本土半导体制造的影响。
  2. 需同时考虑“经济效率”与“国家安全”两个维度。

#### **Q4: 关税收入预测 (Tariff Revenue Forecasting)**
 Raising tariff rates may increase government tariff revenue in the short term but reduce trade volumes, potentially lowering revenue over time. Develop a model to analyze the short- and medium-term impact of U.S. tariff adjustments on U.S. tariff revenue. Predict the net change resulting from these adjustments in U.S. tariff revenue during the second term of the Trump administration
- **机制**: 短期税率提高增加收入 vs 中期贸易量萎缩减少收入（拉弗曲线效应）。
- **任务**: 
  1. 建立短、中期影响模型。
  2. 预测特朗普第二任期内美国关税收入的**净变化**。

#### **Q5: 反制措施与制造业回流 (Countermeasures & Reshoring)**
 U.S. tariff hikes may trigger countermeasures from trading partners. For instance, China imposed reciprocal tariff countermeasures and implemented targeted export controls on rare earths, lithium batteries, etc. [9]. These countermeasures will undoubtedly bring complex impacts on U.S. foreign trade,
 thereby exerting comprehensive and profound effects on agriculture, industry, and other sectors within the United States, and may also affect financial markets such as the U.S. dollar, U.S. Treasury bonds, and virtual currencies. Select or construct economic indicators to model the short- and medium-term impact of U.S. tariff adjustments on the U.S. economy. Use the model to evaluate whether the "reciprocal
 tariffs" policy can genuinely drive manufacturing reshoring.
- **背景**: 中国反制（稀土、锂电池出口管制等）对美国农业、工业、金融市场（美元、美债）产生复杂影响。
- **任务**: 
  1. 选择或构建经济指标体系。
  2. 评估关税政策能否真正推动美国“制造业回流”。

### 3. 数据来源与说明 (Data)
The attached data provides U.S. foreign trade data from 2020 onward, sourced from U.S. Trade & Tariff Data [6]. Teams are not limited to this data and may obtain additional trade data from official sources such as [4] or non-tariff policy information from sources like [9]. Reasonable simulated data is also permitted- **附件数据**: 2020年起美国对外贸易数据（来源：US Trade & Tariff Data）。
- **允许扩展**: 
  - 中国海关总署 (GACC) 数据。
  - 宏观经济数据（IMF, WTO）。
  - 允许合理的模拟数据 (Simulated data is permitted)。

### 4. Reference
[4] General Administration of Customs of the People's Republic of China,
 Customs Statistics.
 http://www.customs.gov.cn/customs/302249/zfxxgk/2799825/302274/index.html
 [5] China Automotive News, U.S. Establishes New Tariff Barriers: Impact on
 Imported Cars?
 http://www.cnautonews.com/yaowen/2025/02/28/detail_20250228372164.html
 [6] Data Web: U.S. Trade & Tariff Data.
 https://dataweb.usitc.gov/
 [7] Stephen Miran. AUser’s Guide to Restructuring the Global Trading System.
 Hudson Bay Capital.
 https://www.hudsonbaycapital.com/documents/FG/hudsonbay/research/638199_
 A_Users_Guide_to_Restructuring_the_Global_Trading_System.pdf
 [8] Digital Economy Laboratory, University of International Business and
 Economics, Monthly Monitoring Report on China-U.S. Goods Trade (Jan-Aug 2025).
 https://delab.uibe.edu.cn/kydt/cgzs/2025n/2025n8yjcbg/d9650830544c49e28126
 62f722b08325.htm
 [9] Ministry of Commerce of the People's Republic of China, Announcements &
 Orders.
 https://www.mofcom.gov.cn/zcfb/blgg/index.htm