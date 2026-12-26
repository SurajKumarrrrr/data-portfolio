-- Order lines joined to product master data, with cost and margin per line.
select
    i.*,
    p.product_name,
    p.category,
    i.quantity * p.unit_cost as line_cost,
    i.line_revenue - i.quantity * p.unit_cost as line_margin
from stg_order_items as i
inner join stg_products as p
    on i.product_id = p.product_id
