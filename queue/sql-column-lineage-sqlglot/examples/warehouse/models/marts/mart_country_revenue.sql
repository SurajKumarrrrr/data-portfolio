select
    c.country_code,
    count(distinct f.customer_id) as customers,
    sum(f.order_total) as revenue,
    avg(c.lifetime_value) as avg_lifetime_value
from fct_orders as f
inner join dim_customers as c
    on f.customer_id = c.customer_id
group by c.country_code
