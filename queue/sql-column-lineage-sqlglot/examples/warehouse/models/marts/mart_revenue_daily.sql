select
    f.order_date,
    count(*) as orders,
    sum(f.order_total) as revenue,
    sum(f.items_margin) as margin,
    avg(f.order_total) as avg_order_value
from fct_orders as f
where f.status = 'completed'
group by f.order_date
