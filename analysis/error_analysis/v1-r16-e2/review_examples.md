# Manual review sample

Fine-grained categories below are heuristic suggestions. Confirm or replace them in 
`review_sample.csv` using the `reviewer_category` and `reviewer_notes` columns.

## 1. `live_multiple_3-2-0`

- Official error: `wrong_values`
- Suggested category: `location` (high confidence)
- Candidate tools: `["uber.ride","api.weather"]`

**Request:** Get weather of Ha Noi for me

**Gold:** `[{"api.weather":{"loc":["Ha Noi, Vietnam"]}}]`

**Prediction:** `[{"arguments":{"loc":"Ha Noi"},"name":"api.weather"}]`

**Detected mismatch:** `[{"accepted":["Ha Noi, Vietnam"],"argument":"loc","predicted":"Ha Noi","tool":"api.weather"}]`

## 2. `live_multiple_18-4-10`

- Official error: `wrong_tool`
- Suggested category: `tool_selection` (high confidence)
- Candidate tools: `["OpenWeatherMap.get_current_weather","ControlAppliance.execute","HNA_WQA.search","HNA_NEWS.search","cookbook.search_recipe"]`

**Request:** what is 'airtificial intelligence', fetch news from 2023.10.1 to 2023.10.7

**Gold:** `[{"HNA_NEWS.search":{"category":["","General"],"date_range":["2023-10-01 to 2023-10-07"],"keyword":["artificial intelligence","ai"],"language":["","EN"],"sort_by":["","date"]}}]`

**Prediction:** `[{"arguments":{"date_range":"2023.10.1 to 2023.10.7","keyword":"airtificial intelligence"},"name":"HNA_WQA.search"}]`

**Detected mismatch:** `[]`

## 3. `multiple_64`

- Official error: `wrong_values`
- Suggested category: `date_time` (high confidence)
- Candidate tools: `["uv_index.get_future","rainfall_prediction","snowfall_prediction"]`

**Request:** Give me the UV index for Tokyo for tomorrow, June01 2023.

**Gold:** `[{"uv_index.get_future":{"date":["06-01-2023"],"location":["Tokyo"]}}]`

**Prediction:** `[{"arguments":{"date":"2023-06-01","location":"Tokyo"},"name":"uv_index.get_future"}]`

**Detected mismatch:** `[{"accepted":["06-01-2023"],"argument":"date","predicted":"2023-06-01","tool":"uv_index.get_future"}]`

## 4. `multiple_51`

- Official error: `wrong_values`
- Suggested category: `value_mismatch_unresolved` (low confidence)
- Candidate tools: `["dice_roll_probability","flip_coin_probability","shuffle_card_probability"]`

**Request:** Calculate the probability of rolling a sum of 7 on a roll of two dice.

**Gold:** `[{"dice_roll_probability":{"desired_sum":[7],"n_rolls":[2],"sides_per_die":[6]}}]`

**Prediction:** `[{"arguments":{"desired_sum":7,"sides_per_die":6},"name":"dice_roll_probability"}]`

**Detected mismatch:** `[]`

## 5. `live_multiple_87-38-4`

- Official error: `wrong_values`
- Suggested category: `enum_alias` (high confidence)
- Candidate tools: `["default.add_default_value","add_mtnards_server","add_postgres_server","dartfx_help","list_servers"]`

**Request:** List all openai servers

**Gold:** `[{"list_servers":{"type":["openai"]}}]`

**Prediction:** `[{"arguments":{"type":"openapi"},"name":"list_servers"}]`

**Detected mismatch:** `[{"accepted":["openai"],"argument":"type","predicted":"openapi","tool":"list_servers"}]`

## 6. `multiple_94`

- Official error: `wrong_values`
- Suggested category: `literal_copy_or_normalization` (medium confidence)
- Candidate tools: `["hotel_room_pricing.get","car_rental_pricing.get","flight_ticket_pricing.get"]`

**Request:** I want to book a suite with queen size bed for 3 nights in Hilton New York. Can you find the pricing for me?

**Gold:** `[{"hotel_room_pricing.get":{"hotelName":["Hilton New York"],"nights":[3],"roomType":["suite with queen size bed"]}}]`

**Prediction:** `[{"arguments":{"hotelName":"Hilton New York","nights":3,"roomType":"Suite"},"name":"hotel_room_pricing.get"}]`

**Detected mismatch:** `[{"accepted":["suite with queen size bed"],"argument":"roomType","predicted":"Suite","tool":"hotel_room_pricing.get"}]`

## 7. `live_multiple_44-17-0`

- Official error: `extra_args`
- Suggested category: `extra_argument` (high confidence)
- Candidate tools: `["TransactionsV2","Alltransactions","get_company_info","collect_customer_names","ClientAddress.set_address","TotalTransactions.calculate","BankStatementOverView","transaction_summary.generate"]`

**Request:** Can you provide an overview of my business checking account at U.S. Bank for the statement period from October 1, 2019, to October 31, 2019? The account number is 1-523-1713-5704, and it's under the name SILVER BUSINESS CHECKING. The beginning balance was $5,532.01, and the ending balance was $6,737.37. There were other deposits totaling $7,132.76 and withdrawals amounting to $5,927.40.

**Gold:** `[{"BankStatementOverView":{"account_number":["1-523-1713-5704"],"account_type":["checking"],"bank_name":["U.S. Bank"],"full_name":["SILVER BUSINESS CHECKING"],"transaction_overview":[{"end_date":["2019-10-31"],"start_date":["2019-10-01"],"total_deposits":[7132.76],"total_withdrawals":[5927.4]}]}}]`

**Prediction:** `[{"arguments":{"account_number":"1-523-1713-5704","account_type":"checking","bank_name":"U.S. Bank","ending_balance":6737.37,"full_name":"SILVER BUSINESS CHECKING","starting_balance":5532.01,"transaction_overview":{"end_date":"2019-10-31","start_date":"2019-10-01","total_deposits":7132.76,"total_withdrawals":5927.4}},"name":"BankStatementOverView"}]`

**Detected mismatch:** `[]`

## 8. `live_multiple_75-34-1`

- Official error: `wrong_values`
- Suggested category: `default_inference` (medium confidence)
- Candidate tools: `["get_current_weather","add_postgres_server","dartfx_help"]`

**Request:** I'd like to set up a connection to our new PostgreSQL server using the nickname 'PrimaryDB'. The host is 'plgah.ca' and the port is the default one. The database name will be 'maindb', with admin username and a password '12341234'.

**Gold:** `[{"add_postgres_server":{"database":["maindb"],"host":["plgah.ca"],"nickname":["PrimaryDB"],"password":["12341234"],"port":["",5432],"username":["admin"]}}]`

**Prediction:** `[{"arguments":{"database":"maindb","host":"plgah.ca","nickname":"PrimaryDB","password":"12341234","username":"postgres"},"name":"add_postgres_server"}]`

**Detected mismatch:** `[{"accepted":["admin"],"argument":"username","predicted":"postgres","tool":"add_postgres_server"}]`

## 9. `multiple_58`

- Official error: `wrong_values`
- Suggested category: `numeric_unit` (medium confidence)
- Candidate tools: `["doctor.search","lawyer.search"]`

**Request:** Search for divorce law specialists in Los Angeles

**Gold:** `[{"lawyer.search":{"expertise":["Divorce"],"location":["Los Angeles","Los Angeles, CA","LA"]}}]`

**Prediction:** `[{"arguments":{"expertise":"Marriage","location":"Los Angeles"},"name":"lawyer.search"}]`

**Detected mismatch:** `[{"accepted":["Divorce"],"argument":"expertise","predicted":"Marriage","tool":"lawyer.search"}]`

## 10. `live_multiple_630-160-10`

- Official error: `wrong_values`
- Suggested category: `default_or_boolean` (medium confidence)
- Candidate tools: `["Payment_1_RequestPayment","Payment_1_MakePayment"]`

**Request:** Could you initiate a request for 15500 cents from Amelia's account, and set the privacy of the transaction to public?

**Gold:** `[{"Payment_1_RequestPayment":{"amount":[15500.0],"private_visibility":["",false],"receiver":["Amelia"]}}]`

**Prediction:** `[{"arguments":{"amount":15500.0,"private_visibility":true,"receiver":"Amelia"},"name":"Payment_1_RequestPayment"}]`

**Detected mismatch:** `[{"accepted":["",false],"argument":"private_visibility","predicted":true,"tool":"Payment_1_RequestPayment"}]`

## 11. `multiple_10`

- Official error: `wrong_values`
- Suggested category: `list_structure` (medium confidence)
- Candidate tools: `["database.modify_columns","database.create_backup"]`

**Request:** I need to delete some columns from my employees database on personal_data table. I want to remove their email addresses and social security numbers to respect privacy.

**Gold:** `[{"database.modify_columns":{"columns":[["email","ssn"],["ssn","email"],["email","social_security_number"],["social_security_number","email"],["email","social security number"],["social security number","email"]],"db_name":["employees"],"operation":["delete"],"table":["personal_data"]}}]`

**Prediction:** `[{"arguments":{"columns":["email","social_security_number"],"db_name":"personal_data","operation":"delete","table":"employees"},"name":"database.modify_columns"}]`

**Detected mismatch:** `[{"accepted":[["email","ssn"],["ssn","email"],["email","social_security_number"],["social_security_number","email"],["email","social security number"],["social security number","email"]],"argument":"columns","predicted":["email","social_security_number"],"tool":"database.modify_columns"},{"accepted":["employees"],"argument":"db_name","predicted":"personal_data","tool":"database.modify_columns"},{"accepted":["personal_data"],"argument":"table","predicted":"employees","tool":"database.modify_columns"}]`

## 12. `multiple_179`

- Official error: `missing_args`
- Suggested category: `missing_argument` (high confidence)
- Candidate tools: `["poker_probability.full_house","hospital.locate","find_recipe"]`

**Request:** What is the probability of getting a full house in poker?

**Gold:** `[{"poker_probability.full_house":{"deck_size":[52],"hand_size":[5]}}]`

**Prediction:** `[{"arguments":{},"name":"poker_probability.full_house"}]`

**Detected mismatch:** `[]`
