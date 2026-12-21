
# NewsIntel AI - Day 1 Data Engineering Report

## Dataset
- Source: Hugging Face
- Dataset: valurank/News_Articles_Categorization
- Original records: 3722
- Original columns: Text, Category
- Number of categories: 8

## Data Cleaning
- Removed duplicate article copies: 4
- Removed inspected invalid short records: 3
- Missing values: 0
- Remaining duplicate articles: 0
- Final records: 3715

## Categories
World, Entertainment, Science, Health,
Business, Sports, Politics, Tech

## Data Splitting
- Training: 70%
- Validation: 15%
- Testing: 15%
- Stratified sampling: Yes
- Random state: 42

## Data Quality
- Missing values checked
- Duplicate articles checked
- Short records inspected
- Category labels standardized
- Category distributions verified
