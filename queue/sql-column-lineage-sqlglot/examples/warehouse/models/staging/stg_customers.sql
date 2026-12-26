-- One row per customer, cleaned names and normalised contact fields.
select
    c.id as customer_id,
    c.first_name || ' ' || c.last_name as full_name,
    lower(trim(c.email)) as email,
    upper(c.country_code) as country_code,
    cast(c.created_at as date) as signup_date
from raw.customers as c
