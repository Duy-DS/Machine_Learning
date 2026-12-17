# Data Dictionary — Hotel Booking Cancellation Prediction

- **Source:** Hotel Booking Demand dataset (`data/raw/hotel_bookings.csv`), originally `119,390` rows × `32` columns.
- **After deduplication:** `87,396` rows (`63,371` Not Canceled [`0`, `72.51%`]; `24,025` Canceled [`1`, `27.49%`]).

## 1. Target Variable
| Column | Type | Description |
| :--- | :--- | :--- |
| `is_canceled` | `int` (`0`/`1`) | `1` if the booking was canceled, `0` otherwise. |

## 2. Raw Input Features Retained (Pre-Booking & Booking-Time)
| Column | Type | Missing Handling | Notes |
| :--- | :--- | :--- | :--- |
| `hotel` | `str` | None | `City Hotel` or `Resort Hotel` |
| `lead_time` | `int` | None | Days between booking date and arrival date |
| `arrival_date_month` | `str` | None | Month of arrival (`January`–`December`) |
| `arrival_date_week_number` | `int` | None | Week number of year (`1`–`53`) |
| `arrival_date_day_of_month` | `int` | None | Day of month (`1`–`31`) |
| `stays_in_weekend_nights` | `int` | None | Weekend nights (Sat/Sun) booked |
| `stays_in_week_nights` | `int` | None | Weeknights (Mon–Fri) booked |
| `adults` | `int` | None | Number of adults |
| `children` | `int` | Fill `0` | Number of children (4 missing values in raw CSV) |
| `babies` | `int` | None | Number of babies |
| `meal` | `str` | None | Meal package (`BB`, `FB`, `HB`, `SC`, `Undefined`) |
| `country` | `str` | Fill `'Unknown'` | Country ISO code; grouped to top-15 + `'Other'` inside train-fitted Pipeline |
| `market_segment` | `str` | None | Market segment (`Online TA`, `Offline TA/TO`, `Direct`, `Groups`, `Corporate`, etc.) |
| `distribution_channel` | `str` | None | Booking channel (`TA/TO`, `Direct`, `Corporate`, `GDS`, `Undefined`) |
| `is_repeated_guest` | `int` | None | `1` if repeated guest, `0` otherwise |
| `previous_cancellations` | `int` | None | Prior canceled bookings by the customer |
| `previous_bookings_not_canceled` | `int` | None | Prior non-canceled bookings by the customer |
| `reserved_room_type` | `str` | None | Code of room type reserved |
| `booking_changes` | `int` | None | Number of modifications made to the booking |
| `deposit_type` | `str` | None | `No Deposit`, `Non Refund`, or `Refundable` |
| `agent` | `str` | Fill `'Unknown'` | Travel agency ID; grouped to top-20 + `'Other'` inside train-fitted Pipeline |
| `days_in_waiting_list` | `int` | None | Days the booking waited before confirmation |
| `customer_type` | `str` | None | `Transient`, `Transient-Party`, `Contract`, `Group` |
| `adr` | `float` | None | Average Daily Rate |
| `required_car_parking_spaces` | `int` | None | Number of parking spaces requested |
| `total_of_special_requests` | `int` | None | Number of special requests |

## 3. Engineered Features (`src/data/preprocess.py`)
| Column | Formula / Logic | Rationale |
| :--- | :--- | :--- |
| `total_stay` | `stays_in_weekend_nights + stays_in_week_nights` | Total nights stayed |
| `total_guests` | `adults + children + babies` | Total party size |
| `cancellation_rate` | `previous_cancellations / (previous_cancellations + previous_bookings_not_canceled + 1e-6)` | Historical guest cancellation propensity |
| `adr_per_guest` | `adr / max(total_guests, 1)` | Effective nightly price per guest |
| `has_company` | `'1'` if `company != 'Unknown'` else `'0'` | Captures >94% missing `company` column cleanly |

## 4. Excluded Columns (Anti-Leakage & Generalization Policy)
| Column | Reason Excluded |
| :--- | :--- |
| `reservation_status` | Directly encodes final outcome (`Check-Out`, `Canceled`, `No-Show`) |
| `reservation_status_date` | Post-outcome timestamp (caused target leakage in original notebook via `res_year`, `res_month`, `res_day`) |
| `assigned_room_type` | Assigned at check-in/allocation; unavailable reliably at booking time |
| `arrival_date_year` | Prevents memorizing historical years (`2015`–`2017`) |
| `company` | >94% missing (`112,593` / `119,390`); replaced by `has_company` |

