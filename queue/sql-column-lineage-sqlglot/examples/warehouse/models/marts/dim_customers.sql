-- Customer dimension with lifetime metrics from completed orders.
with customer_orders as (
    select
        f.customer_id,
        min(f.order_date) as first_order_date,
        max(f.order_date) as last_order_date,
        count(*) as order_count,
        sum(f.order_total) as lifetime_value
    from fct_orders as f
    where f.status = 'completed'
    group by f.customer_id
)

select
    c.customer_id,
    c.full_name,
    c.email,
    c.country_code,
    c.signup_date,
    co.first_order_date,
    co.last_order_date,
    coalesce(co.order_count, 0) as order_count,
    coalesce(co.lifetime_value, 0) as lifetime_value,
    case
        when co.lifetime_value >= 500 then 'gold'
        when co.order_count >= 1 then 'active'
        else 'prospect'
    end as customer_segment
from stg_customers as c
left join customer_orders as co
    on c.customer_id = co.customer_id
