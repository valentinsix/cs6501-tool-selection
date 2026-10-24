# Manual review sample

Fine-grained categories below are heuristic suggestions. Confirm or replace them in 
`review_sample.csv` using the `reviewer_category` and `reviewer_notes` columns.

## 1. `live_multiple_4-2-1`

- Official error: `wrong_values`
- Suggested category: `location` (high confidence)
- Candidate tools: `["uber.ride","api.weather"]`

**Request:** Tìm chuyến xe cho tôi từ Hà Nội loại Plus trong 10 phút nữa. Address: 123 Hanoi Street

**Gold:** `[{"uber.ride":{"loc":["123 Hanoi Street"],"time":[10],"type":["plus"]}}]`

**Prediction:** `[{"arguments":{"loc":"123 Hanoi Street, Hà Nội, Vietnam","time":10,"type":"plus"},"name":"uber.ride"}]`

**Detected mismatch:** `[{"accepted":["123 Hanoi Street"],"argument":"loc","predicted":"123 Hanoi Street, Hà Nội, Vietnam","tool":"uber.ride"}]`

## 2. `multiple_64`

- Official error: `wrong_values`
- Suggested category: `date_time` (high confidence)
- Candidate tools: `["uv_index.get_future","rainfall_prediction","snowfall_prediction"]`

**Request:** Give me the UV index for Tokyo for tomorrow, June01 2023.

**Gold:** `[{"uv_index.get_future":{"date":["06-01-2023"],"location":["Tokyo"]}}]`

**Prediction:** `[{"arguments":{"date":"2023-06-01","location":"Tokyo"},"name":"uv_index.get_future"}]`

**Detected mismatch:** `[{"accepted":["06-01-2023"],"argument":"date","predicted":"2023-06-01","tool":"uv_index.get_future"}]`

## 3. `multiple_51`

- Official error: `wrong_values`
- Suggested category: `value_mismatch_unresolved` (low confidence)
- Candidate tools: `["dice_roll_probability","flip_coin_probability","shuffle_card_probability"]`

**Request:** Calculate the probability of rolling a sum of 7 on a roll of two dice.

**Gold:** `[{"dice_roll_probability":{"desired_sum":[7],"n_rolls":[2],"sides_per_die":[6]}}]`

**Prediction:** `[{"arguments":{"desired_sum":7,"sides_per_die":6},"name":"dice_roll_probability"}]`

**Detected mismatch:** `[]`

## 4. `live_multiple_24-5-1`

- Official error: `wrong_tool`
- Suggested category: `tool_selection` (high confidence)
- Candidate tools: `["search_products","get_product_details"]`

**Request:** Kak rok shimmer nya ada size XL ga?

**Gold:** `[{"search_products":{"brand":["",null],"category":["clothing"],"color":["",null],"price_max":["",null],"price_min":["",0.0],"size":["XL","Extra Large"]}}]`

**Prediction:** `[{"arguments":{"item_id":"SHIMMER_XL"},"name":"get_product_details"}]`

**Detected mismatch:** `[]`

## 5. `multiple_7`

- Official error: `multiple_calls`
- Suggested category: `call_count` (high confidence)
- Candidate tools: `["wildlife_population.assess_growth","ecological_impact.analyze"]`

**Request:** How to assess the population growth in deer and their impact on woodland in Washington state over the past decade?

**Gold:** `[{"wildlife_population.assess_growth":{"duration":[10],"location":["Washington state","WA","Washington"],"species":["deer","Deer"]}}]`

**Prediction:** `[{"arguments":{"duration":10,"location":"Washington state","species":"deer"},"name":"wildlife_population.assess_growth"},{"arguments":{"ecosystem":"woodland","location":"Washington state","species":"deer","timeframe":10},"name":"ecological_impact.analyze"}]`

**Detected mismatch:** `[]`

## 6. `multiple_33`

- Official error: `wrong_values`
- Suggested category: `numeric_unit` (medium confidence)
- Candidate tools: `["calculate_derivative","calculate_integral"]`

**Request:** Find the integral of the function f(x) = 3x^2 from 1 to 2.

**Gold:** `[{"calculate_integral":{"a":[1],"b":[2],"func":["3x**2","lambda x: 3x**2"]}}]`

**Prediction:** `[{"arguments":{"a":1,"b":2,"func":"f(x)"},"name":"calculate_integral"}]`

**Detected mismatch:** `[{"accepted":["3x**2","lambda x: 3x**2"],"argument":"func","predicted":"f(x)","tool":"calculate_integral"}]`

## 7. `live_multiple_88-38-5`

- Official error: `wrong_values`
- Suggested category: `enum_alias` (high confidence)
- Candidate tools: `["default.add_default_value","add_mtnards_server","add_postgres_server","dartfx_help","list_servers"]`

**Request:** I need to see all the MTNA servers we have. Could you fetch that list for me?

**Gold:** `[{"list_servers":{"type":["all",""]}}]`

**Prediction:** `[{"arguments":{"type":"mtna"},"name":"list_servers"}]`

**Detected mismatch:** `[{"accepted":["all",""],"argument":"type","predicted":"mtna","tool":"list_servers"}]`

## 8. `live_multiple_9-4-1`

- Official error: `no_call`
- Suggested category: `no_call` (high confidence)
- Candidate tools: `["OpenWeatherMap.get_current_weather","ControlAppliance.execute","HNA_WQA.search","HNA_NEWS.search","cookbook.search_recipe"]`

**Request:** what is Imjin war

**Gold:** `[{"HNA_WQA.search":{"keyword":["Imjin war"],"language":["","EN"],"max_results":["",10],"result_format":["","text"]}}]`

**Prediction:** `I cannot search for historical events or news about the Imjin War with the tools available to me. Please try a different query.`

**Detected mismatch:** `[]`

## 9. `multiple_149`

- Official error: `missing_args`
- Suggested category: `missing_argument` (high confidence)
- Candidate tools: `["hotel_booking","sentiment_analysis","get_time_difference","calculate_bmi"]`

**Request:** Analyze the sentiment of a customer review 'I love the food here! It's always fresh and delicious.'.

**Gold:** `[{"sentiment_analysis":{"language":["english","English"],"text":["I love the food here! It's always fresh and delicious."]}}]`

**Prediction:** `[{"arguments":{"text":"I love the food here! It's always fresh and delicious."},"name":"sentiment_analysis"}]`

**Detected mismatch:** `[]`

## 10. `live_multiple_341-133-5`

- Official error: `wrong_values`
- Suggested category: `default_inference` (medium confidence)
- Candidate tools: `["Media_3_FindMovies","Media_3_PlayMovie","Music_3_PlayMedia","Music_3_LookupMusic"]`

**Request:** Find me some Pop songs from '19 on the Ores Aixmis album.

**Gold:** `[{"Music_3_LookupMusic":{"album":["Ores Aixmis"],"artist":["","dontcare"],"genre":["Pop"],"year":[2019]}}]`

**Prediction:** `[{"arguments":{"album":"19 on the Ores Aixmis","genre":"Pop"},"name":"Music_3_LookupMusic"}]`

**Detected mismatch:** `[{"accepted":["Ores Aixmis"],"argument":"album","predicted":"19 on the Ores Aixmis","tool":"Music_3_LookupMusic"}]`

## 11. `multiple_29`

- Official error: `wrong_values`
- Suggested category: `literal_copy_or_normalization` (medium confidence)
- Candidate tools: `["functions.zero","functions.intersect"]`

**Request:** Find the intersection points of the functions y=3x+2 and y=2x+3.

**Gold:** `[{"functions.intersect":{"function1":["3x + 2","lambda x: 3x + 2"],"function2":["2x + 3","lambda x: 2x + 3"]}}]`

**Prediction:** `[{"arguments":{"function1":"y=3x+2","function2":"y=2x+3"},"name":"functions.intersect"}]`

**Detected mismatch:** `[{"accepted":["3x + 2","lambda x: 3x + 2"],"argument":"function1","predicted":"y=3x+2","tool":"functions.intersect"},{"accepted":["2x + 3","lambda x: 2x + 3"],"argument":"function2","predicted":"y=2x+3","tool":"functions.intersect"}]`

## 12. `multiple_56`

- Official error: `wrong_values`
- Suggested category: `schema_semantics` (low confidence)
- Candidate tools: `["volume_traded","total_revenue","avg_closing_price"]`

**Request:** Find the average closing price of Apple stock in the past 60 days

**Gold:** `[{"avg_closing_price":{"company":["Apple"],"data_source":["yahoo finance",""],"days":[60]}}]`

**Prediction:** `[{"arguments":{"company":"AAPL","days":60},"name":"avg_closing_price"}]`

**Detected mismatch:** `[{"accepted":["Apple"],"argument":"company","predicted":"AAPL","tool":"avg_closing_price"}]`
