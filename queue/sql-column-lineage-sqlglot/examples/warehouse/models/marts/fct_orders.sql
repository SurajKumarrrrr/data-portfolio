-- Order fact: revenue, margin and payment status per order.
with totals as (
    select * from int_order_totals
),

payments as (
    select * from int_order_payments
)

select
    o.order_id,
    o.customer_id,
    o.order_date,
    o.status,
    t.items_revenue,
    o.shipping_cost,
    t.items_revenue + o.shipping_cost as order_total,
    t.items_margin,
    t.item_count,
    coalesce(pm.amount_paid, 0) as amount_paid,
    coalesce(pm.amount_paid, 0) >= t.items_revenue + o.shipping_cost as is_fully_paid
from stg_orders as o
inner join totals as t
    on o.order_id = t.order_id
left join payments as pm
    on o.order_id = pm.order_id
